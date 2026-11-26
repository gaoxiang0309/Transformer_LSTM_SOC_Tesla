"""构造未知初始 SOC 的冷启动 episode 数据（方案 B 数据准备）。

每个 episode 从一个新的接入时刻开始，接入前历史不进入输入；局部 Ah
从接入点重新积分（梯形法）。参考 SOC 只作为离线监督和评价标签，不进入特征。
与旧 prepare_data.py（source_file 边界、Ah 从文件段起点积分）的区别仅在于：
序列边界改为 access_episode、局部 Ah 从接入点归零；V/I/T 清洗规则保持一致。
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from config import load_config


TEMPERATURES = ("-20C", "-10C", "0C", "10C", "25C", "40C")
FEATURE_NAMES = ["Voltage", "Current", "Battery_Temp_degC"]
PARKING_CURRENT_A = 0.05
MIN_SAMPLE_INTERVAL_S = 0.5


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "episode"


def cycle_label(meas):
    raw = getattr(meas, "Cycle_Label", "")
    for value in np.asarray(raw).reshape(-1):
        text = str(value).strip()
        if text:
            return text
    return "unknown"


def read_meas(path):
    from scipy.io import loadmat

    data = loadmat(path, squeeze_me=True, struct_as_record=False)
    if "meas" not in data:
        raise ValueError(f"{path} 缺少 meas 结构")
    meas = data["meas"]
    columns = {}
    for name in FEATURE_NAMES + ["SOC", "Time"]:
        if not hasattr(meas, name):
            raise ValueError(f"{path} 缺少 meas.{name}")
        columns[name] = np.asarray(getattr(meas, name), dtype=np.float64).reshape(-1)
    count = min(len(values) for values in columns.values())
    x = np.column_stack([columns[name][:count] for name in FEATURE_NAMES])
    y = columns["SOC"][:count]
    time = columns["Time"][:count]
    return x, y, time, cycle_label(meas)


def is_charge(label, filename):
    text = f"{label} {filename}".upper()
    return "CC_CV" in text or "CHARGE" in text


def filter_rows(x, y, time):
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y) & np.isfinite(time)
    valid &= (x[:, 0] > 1.0) & (x[:, 0] < 6.0)
    valid &= np.abs(x[:, 1]) < 50.0
    valid &= (x[:, 2] > -60.0) & (x[:, 2] < 90.0)
    valid &= (y > -0.1) & (y < 1.1)
    return x[valid], y[valid], time[valid], int((~valid).sum()), valid


def resample_mask(time):
    keep = np.zeros(len(time), dtype=bool)
    last = None
    for index, value in enumerate(time):
        if last is None or value - last >= MIN_SAMPLE_INTERVAL_S:
            keep[index] = True
            last = value
    return keep


def split_time_gaps(time, max_gap_seconds):
    if max_gap_seconds <= 0 or len(time) < 2:
        return [(0, len(time))]
    cuts = np.flatnonzero(np.diff(time) > max_gap_seconds) + 1
    bounds = [0] + cuts.tolist() + [len(time)]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]


def split_long_parking(x, max_parking_seconds, sample_interval_s):
    if max_parking_seconds <= 0:
        return [(0, len(x))]
    rest = np.abs(x[:, 1]) <= PARKING_CURRENT_A
    edges = np.diff(np.concatenate(([0], rest.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    max_points = max_parking_seconds / sample_interval_s
    parts = []
    cursor = 0
    for start, end in zip(starts, ends):
        if end - start > max_points:
            if start > cursor:
                parts.append((cursor, int(start)))
            cursor = int(end)
    if cursor < len(x):
        parts.append((cursor, len(x)))
    return parts


def cell_files(root, cell, include_charges):
    cell_root = root / cell
    entries = []
    for temperature in TEMPERATURES:
        folder = cell_root / temperature / "Drive Cycles"
        if not folder.is_dir():
            raise FileNotFoundError(f"找不到驱动循环目录: {folder}")
        for path in sorted(folder.glob("*.mat")):
            charge = is_charge("", path.name)
            if charge and not include_charges:
                continue
            entries.append(
                dict(path=path, temperature=temperature, kind="charge" if charge else "drive")
            )
    return entries


def load_segments(entry, cfg):
    x, y, time, label = read_meas(entry["path"])
    x, y, time, dropped, valid = filter_rows(x, y, time)
    source_rows = np.flatnonzero(valid)
    keep = resample_mask(time)
    x, y, time = x[keep], y[keep], time[keep]
    source_rows = source_rows[keep]
    segments = []
    for gap_start, gap_stop in split_time_gaps(time, cfg.max_gap_seconds):
        gx = x[gap_start:gap_stop]
        gy = y[gap_start:gap_stop]
        gt = time[gap_start:gap_stop]
        grow = source_rows[gap_start:gap_stop]
        if entry["kind"] == "drive":
            boundaries = split_long_parking(gx, cfg.max_parking_seconds, cfg.sample_interval_s)
        else:
            boundaries = [(0, len(gy))]
        for part_number, (start, stop) in enumerate(boundaries, start=1):
            if stop - start < 10:
                continue
            segments.append(
                dict(
                    x=gx[start:stop],
                    y=gy[start:stop],
                    time=gt[start:stop],
                    source_rows=grow[start:stop],
                    label=label,
                    part_number=part_number,
                    dropped=dropped if part_number == 1 else 0,
                )
            )
    return segments


def access_indices(time, fractions, min_tail_seconds):
    eligible = np.flatnonzero((time[-1] - time) >= min_tail_seconds)
    if len(eligible) == 0:
        return []
    selected = []
    for fraction in fractions:
        index = int(round(float(fraction) * (len(eligible) - 1)))
        value = int(eligible[index])
        if value not in selected:
            selected.append(value)
    return selected


def local_ah(current, time, capacity_ah):
    """以梯形积分构造从 episode 起点归零的局部 Ah 比例。"""
    if len(current) == 0:
        return np.empty(0, dtype=np.float64)
    if len(current) == 1:
        return np.zeros(1, dtype=np.float64)
    dt = np.diff(time)
    midpoint = 0.5 * (current[:-1] + current[1:])
    increments = midpoint * dt / 3600.0 / capacity_ah
    return np.concatenate(([0.0], np.cumsum(increments)))


def fit_normalizer(train_arrays, cfg):
    train_x = np.vstack(train_arrays)
    low = np.percentile(train_x, cfg.clip_percentile, axis=0)
    high = np.percentile(train_x, 100.0 - cfg.clip_percentile, axis=0)
    if cfg.use_ah_feature:
        low[-1] = cfg.ah_norm_low
        high[-1] = cfg.ah_norm_high
    for index in range(len(low)):
        if high[index] <= low[index]:
            high[index] = low[index] + 1.0
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-8] = 1.0
    return dict(
        method=cfg.normalization,
        percentile=cfg.clip_percentile,
        low=low.tolist(),
        high=high.tolist(),
        mean=mean.tolist(),
        std=std.tolist(),
    )


def apply_normalizer(x, normalizer):
    low = np.asarray(normalizer["low"], dtype=np.float64)
    high = np.asarray(normalizer["high"], dtype=np.float64)
    if normalizer["method"] == "zscore":
        mean = np.asarray(normalizer["mean"], dtype=np.float64)
        std = np.asarray(normalizer["std"], dtype=np.float64)
        return (x - mean) / std
    return (np.clip(x, low, high) - low) / (high - low)


def build_records(cfg):
    root = Path(cfg.source_dir)
    splits = {
        "train": list(cfg.train_cells),
        "validation": list(cfg.validation_cells),
        "test": list(cfg.test_cells),
    }
    pending = {split: [] for split in splits}
    for split, cells in splits.items():
        for cell in cells:
            for entry in cell_files(root, cell, cfg.include_charges):
                for segment_number, segment in enumerate(load_segments(entry, cfg), start=1):
                    indices = access_indices(
                        segment["time"], cfg.access_fractions, cfg.min_episode_tail_seconds
                    )
                    for access_number, access_index in enumerate(indices, start=1):
                        x_raw = segment["x"][access_index:]
                        y = segment["y"][access_index:]
                        time = segment["time"][access_index:]
                        source_rows = segment["source_rows"][access_index:]
                        if cfg.use_ah_feature:
                            ah = local_ah(x_raw[:, 1], time, cfg.capacity_ah)
                            x_raw = np.column_stack([x_raw, ah])
                        name = safe_name(
                            f"{cell}_{entry['temperature']}_{segment['label']}"
                            f"_part{segment_number:02d}_t0{access_number:02d}"
                        )
                        pending[split].append(
                            dict(
                                cell=cell,
                                temperature=entry["temperature"],
                                kind=entry["kind"],
                                source=str(entry["path"]),
                                case=name,
                                x=x_raw.astype(np.float64),
                                y=y.astype(np.float64),
                                elapsed=(time - time[0]).astype(np.float64),
                                source_rows=source_rows.astype(np.int64),
                                access_start_row=int(source_rows[0]),
                                access_soc=float(y[0]),
                                segment_number=segment_number,
                                access_number=access_number,
                            )
                        )
    if not pending["train"]:
        raise ValueError("没有可用训练 episode，请检查源数据和 min_episode_tail_seconds")
    normalizer = fit_normalizer([item["x"] for item in pending["train"]], cfg)
    return pending, normalizer


def build_records_from_prepared(cfg):
    """从旧项目已清洗的 1 Hz NPZ 构造 episode，作为无 SciPy 环境的可复用入口。

    旧 manifest 已在旧 prepare_data.py 中完成重复时间戳和缺口切分。这里重新反归一化
    V/I/T，只用相对 1 Hz 时间计算局部 Ah，不复用旧的满片段 Ah 通道。
    """
    root = Path(cfg.legacy_processed_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"找不到旧项目处理数据: {manifest_path}")
    old = json.loads(manifest_path.read_text(encoding="utf-8"))
    low = np.asarray(old["normalization"]["low"][:3], dtype=np.float64)
    high = np.asarray(old["normalization"]["high"][:3], dtype=np.float64)
    splits = {
        "train": set(cfg.train_cells),
        "validation": set(cfg.validation_cells),
        "test": set(cfg.test_cells),
    }
    pending = {split: [] for split in splits}
    for record in old["records"]:
        split = next((name for name, cells in splits.items() if record["cell"] in cells), None)
        if split is None:
            continue
        path = root / record["file"].replace("\\", "/")
        with np.load(path, allow_pickle=False) as data:
            stored_x = data["X"].astype(np.float64)
            y_full = data["Y"].astype(np.float64)
        base_x = stored_x[:, :3] * (high - low) + low
        time_full = np.arange(len(y_full), dtype=np.float64) * cfg.sample_interval_s
        indices = access_indices(time_full, cfg.access_fractions, cfg.min_episode_tail_seconds)
        for access_number, access_index in enumerate(indices, start=1):
            x_raw = base_x[access_index:]
            y = y_full[access_index:]
            time = time_full[access_index:]
            source_rows = np.arange(access_index, len(y_full), dtype=np.int64)
            if cfg.use_ah_feature:
                ah = local_ah(x_raw[:, 1], time, cfg.capacity_ah)
                x_raw = np.column_stack([x_raw, ah])
            name = safe_name(
                f"{record['cell']}_{record['temperature']}_{record.get('cycle', record['case'])}"
                f"_part{int(record.get('part', 1)):02d}_t0{access_number:02d}"
            )
            pending[split].append(
                dict(
                    cell=record["cell"],
                    temperature=record["temperature"],
                    kind=record.get("kind", "drive"),
                    source=record.get("source", ""),
                    case=name,
                    x=x_raw,
                    y=y,
                    elapsed=(time - time[0]).astype(np.float64),
                    source_rows=source_rows,
                    access_start_row=int(source_rows[0]),
                    access_soc=float(y[0]),
                    segment_number=int(record.get("part", 1)),
                    access_number=access_number,
                )
            )
    if not pending["train"]:
        raise ValueError("旧项目处理数据中没有可用训练episode")
    return pending, fit_normalizer([item["x"] for item in pending["train"]], cfg)


def prepare(cfg, output=None):
    cfg.validate()
    out = Path(output or cfg.processed_dir)
    if (out / "manifest.json").exists():
        raise FileExistsError(f"已存在 manifest，避免覆盖: {out}")
    source_mode = "raw_mat"
    try:
        pending, normalizer = build_records(cfg)
    except ModuleNotFoundError as error:
        if error.name != "scipy":
            raise
        print("当前环境没有 SciPy，改用旧项目已清洗的 1 Hz 数据构造 episode", flush=True)
        pending, normalizer = build_records_from_prepared(cfg)
        source_mode = "legacy_prepared_1hz"
    feature_set = "vit_ah" if cfg.use_ah_feature else "vit"
    feature_names = list(FEATURE_NAMES)
    if cfg.use_ah_feature:
        feature_names.append("local_Ah_since_access")
    records = []
    summary = {}
    for split, items in pending.items():
        split_dir = out / split
        split_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        points = 0
        for item in items:
            x = apply_normalizer(item["x"], normalizer).astype(np.float32)
            path = split_dir / f"{item['case']}.npz"
            np.savez_compressed(
                path,
                X=x,
                Y=item["y"].astype(np.float32),
                elapsed_s=item["elapsed"].astype(np.float32),
                source_rows=item["source_rows"],
            )
            records.append(
                dict(
                    split=split,
                    cell=item["cell"],
                    temperature=item["temperature"],
                    kind=item["kind"],
                    case=item["case"],
                    file=str(path.relative_to(out)),
                    source=item["source"],
                    start=int(item["source_rows"][0]),
                    access_start_row=item["access_start_row"],
                    access_soc=item["access_soc"],
                    segment_number=item["segment_number"],
                    access_number=item["access_number"],
                    points=int(len(item["y"])),
                    sha256=sha256(path),
                )
            )
            count += 1
            points += len(item["y"])
        summary[split] = dict(episodes=count, points=points)
    manifest = dict(
        schema="unknown_soc_cold_start_v1",
        source_mode=source_mode,
        feature_set=feature_set,
        features=feature_names,
        feature_order=",".join(feature_names),
        target="author_SOC_fraction",
        boundary_status="access_episode",
        information_boundary=dict(
            pre_access_history="forbidden",
            local_ah_reset="at_access_start" if cfg.use_ah_feature else None,
            absolute_time_input=False,
            identity_inputs=False,
            label_used_as_input=False,
        ),
        sampling_interval_s=cfg.sample_interval_s,
        max_gap_seconds=cfg.max_gap_seconds,
        max_parking_seconds=cfg.max_parking_seconds,
        access_fractions=cfg.access_fractions,
        min_episode_tail_seconds=cfg.min_episode_tail_seconds,
        normalizer=normalizer,
        split_rule=dict(
            train_cells=cfg.train_cells,
            validation_cells=cfg.validation_cells,
            test_cells=cfg.test_cells,
            include_charges=cfg.include_charges,
        ),
        summary=summary,
        records=records,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(records)} cold-start episodes -> {out}")
    for split, info in summary.items():
        print(f"  {split:>10}: {info['episodes']} episodes, {info['points']} points")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.source:
        cfg.source_dir = str(args.source.resolve())
    prepare(cfg, args.output)
