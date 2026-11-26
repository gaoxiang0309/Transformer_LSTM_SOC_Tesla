"""评估与结果导出工具：在相同目标时刻比较 Transformer 与协作模型。

输入为短窗Dataset、LSTM和实验元数据；输出预测CSV及分工况/分时间桶/汇总指标。
SOC内部为0～1，误差报告单位为百分点；原始预测不进行静默裁剪。
未知初始 SOC 版本：predictions.csv 额外输出接入点、接入后秒数与温度/工况，
便于按"首次出值/早期误差"与主线二 A/B/C 做共同点对照。
"""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from model.train_utils import loader


def metrics(reference, predicted):
    """计算样本数、MAE/有符号偏差/P95/RMSE/最大误差和超界数，误差以百分点报告。"""
    reference = np.asarray(reference, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    error = predicted - reference
    if error.size == 0:
        raise ValueError("没有可评估样本")
    return dict(
        n=int(error.size),
        mae_pp=float(np.mean(np.abs(error)) * 100),
        signed_bias_pp=float(np.mean(error) * 100),
        p95_abs_pp=float(np.percentile(np.abs(error), 95) * 100),
        rmse_pp=float(np.sqrt(np.mean(error**2)) * 100),
        max_abs_pp=float(np.max(np.abs(error)) * 100),
        outside_0_1=int(np.sum((predicted < 0) | (predicted > 1))),
    )


def _time_bin(elapsed):
    """把接入后秒数映射到"首次出值/早期/中期/长期"分桶。"""
    if elapsed < 300:
        return "first_valid_to_300s"
    if elapsed < 600:
        return "300_to_600s"
    if elapsed < 1200:
        return "600_to_1200s"
    return "1200s_plus"


def evaluate(dataset, model, cfg, device, output, metadata):
    """在相同目标时刻比较 q[t] 与 LSTM 输出，写出预测CSV与分工况/分时间桶/汇总指标。

    :param dataset: 短窗Dataset，每个窗口最后一列即 q[t]。
    :param metadata: 数据版本、窗口、smoke 及边界状态等实验信息。
    :return: 同步保存到 metrics.json 的指标字典。
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    groups = {}
    time_groups = {}
    model.to(device).eval()
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case",
                "source",
                "temperature",
                "kind",
                "access_start_row",
                "access_soc",
                "source_row",
                "elapsed_s",
                "reference_soc",
                "transformer_soc",
                "collaborative_soc",
            ]
        )
        with torch.inference_mode():
            for x, y, seq_ids, ends in loader(dataset, cfg.lstm_batch, False, cfg):
                final = model(x.to(device)).cpu().numpy()
                # q追加在输入特征之后，索引为cfg.input_features（vit_ah下为4）。
                baseline = x[:, -1, cfg.input_features].numpy()
                reference = y.numpy()
                for i, seq_id in enumerate(seq_ids.tolist()):
                    s = dataset.sequences[seq_id]
                    end = int(ends[i])
                    elapsed = float(s.elapsed_s[end]) if s.elapsed_s is not None else float(end)
                    source_row = (
                        int(s.source_rows[end]) if s.source_rows is not None else s.offset + end
                    )
                    temperature = getattr(s, "temperature", "") or ""
                    kind = getattr(s, "kind", "") or ""
                    writer.writerow(
                        [
                            s.name,
                            s.source,
                            temperature,
                            kind,
                            getattr(s, "access_start_row", 0),
                            getattr(s, "access_soc", None),
                            source_row,
                            elapsed,
                            float(reference[i]),
                            float(baseline[i]),
                            float(final[i]),
                        ]
                    )
                    g = groups.setdefault(s.name, [[], [], []])
                    # 每个工况的三个列表依次保存：参考、Transformer、协作模型。
                    for target, value in zip(g, [reference[i], baseline[i], final[i]]):
                        target.append(float(value))
                    bucket = _time_bin(elapsed)
                    time_key = (temperature or "unknown", bucket)
                    time_groups.setdefault(time_key, [[], [], []])
                    for target, value in zip(
                        time_groups[time_key], [reference[i], baseline[i], final[i]]
                    ):
                        target.append(float(value))

    # 第一步：分别计算每个工况的两种模型指标。
    per_case = {}
    for name, values in groups.items():
        per_case[name] = {
            "transformer": metrics(values[0], values[1]),
            "collaborative": metrics(values[0], values[2]),
        }

    # 第二步：按相同 case 顺序合并三个数组，用全部有效点计算加权汇总指标。
    all_values = [[], [], []]
    for values in groups.values():
        for index in range(3):
            all_values[index].extend(values[index])

    by_time_bin = {}
    for (temperature, bucket), values in sorted(time_groups.items()):
        by_time_bin[f"{temperature}_{bucket}"] = {
            "temperature": temperature,
            "elapsed_bin": bucket,
            "transformer": metrics(values[0], values[1]),
            "collaborative": metrics(values[0], values[2]),
        }

    report = dict(
        **metadata,
        units="percentage_points",
        clipped=False,
        aggregate_transformer=metrics(all_values[0], all_values[1]),
        aggregate_collaborative=metrics(all_values[0], all_values[2]),
        per_case=per_case,
        by_time_bin=by_time_bin,
    )
    # macro MAE给每个工况相同权重，另存一项以区别于按点数加权的总MAE。
    macro_mae = {}
    for model_name in ["transformer", "collaborative"]:
        case_mae_values = [case[model_name]["mae_pp"] for case in per_case.values()]
        macro_mae[model_name] = float(np.mean(case_mae_values))
    report["macro_mae_pp"] = macro_mae
    (output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output / "metrics_by_case.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["case", "model", "n", "mae_pp", "signed_bias_pp", "p95_abs_pp", "rmse_pp", "max_abs_pp", "outside_0_1"]
        )
        for name, case_metrics in per_case.items():
            for model_name, model_metrics in case_metrics.items():
                writer.writerow(
                    [
                        name,
                        model_name,
                        model_metrics["n"],
                        model_metrics["mae_pp"],
                        model_metrics["signed_bias_pp"],
                        model_metrics["p95_abs_pp"],
                        model_metrics["rmse_pp"],
                        model_metrics["max_abs_pp"],
                        model_metrics["outside_0_1"],
                    ]
                )
    with (output / "metrics_by_time.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "model", "n", "mae_pp", "signed_bias_pp", "p95_abs_pp", "rmse_pp"])
        for group, item in by_time_bin.items():
            for model_name in ["transformer", "collaborative"]:
                model_metrics = item[model_name]
                writer.writerow(
                    [
                        group,
                        model_name,
                        model_metrics["n"],
                        model_metrics["mae_pp"],
                        model_metrics["signed_bias_pp"],
                        model_metrics["p95_abs_pp"],
                        model_metrics["rmse_pp"],
                    ]
                )
    return report
