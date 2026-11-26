# Transformer–LSTM SOC：Tesla Model 3 2170 行车SOC（未知初始 SOC 冷启动）

本项目沿用论文《Collaborative framework of Transformer and LSTM for enhanced state-of-charge estimation》的两阶段特征融合结构，数据使用 McMaster University 公开的 **Tesla Model 3 2170**，本轮**只做行车状态 SOC**，且任务边界已切换为**未知初始 SOC 冷启动**（方案 B）：不知道接入时刻的真实 SOC，只用接入后的 V/I/T 与从接入点归零的局部 Ah 估计当前 SOC。这是方法适配，不是论文 CALCE A123 实验数字的复刻。

```text
局部Ah[t] = ∫(接入点→t) I dτ / 4.5 Ah     # 接入前历史禁止，接入点归零（梯形积分）
长窗[V,I,T,Ah] → Transformer Encoder → 初估 q[s]
短窗[V,I,T,Ah,q,anchor,ΔAh_60,ΔAh_300] → LSTM → α·anchor + (1−α)·q + 残差 → 当前SOC
anchor[t] = q[接入后首个有效时刻] + a(T)·Ah[t]   # Q0=接入后首个q（不再用文件段首历史）
```

## 1. 本轮任务边界

| 决策 | 本项目的做法 |
|---|---|
| 行车 vs 充电 | **只训练行车**。REORDERED/HWCUST/HWGRADE 文件进入数据集；CC-CV 充电文件整体排除 |
| 状态判据 | 按文件/循环类型（充电事件）划分，**不按电流符号**；行车中的回馈、放电、短停车都保留 |
| 序列边界 | **access_episode**：每个 episode 从一个接入时刻开始（`access_fractions=[0.2,0.5,0.8]`，`roster_seed=20261118`），**接入前数据禁止进入模型** |
| 局部 Ah | 从**接入点归零**、用真实时间差做梯形积分（`Ah=∫I dt/4.5Ah`），只由电流得到、不读取真实 SOC；与旧版"从文件满充起点累计"不同 |
| 信息边界 | 不输入真实 SOC/初值、满充起点累计 Ah/Wh、文件行号、绝对时间戳、Cycle_Label/Test_Cell（身份字段仅用于分组）；局部 Ah 从接入点归零 |
| 物理锚（A） | `anchor = Q0 + a(T)·Ah`，其中 **Q0 = 接入后首个有效 q**（冷启动自然定义），`a(T)=4.5/C(T)`；输出 `α·anchor+(1−α)·q+残差`（`anchor_mode=dual`，α 初始化≈1） |
| 短窗 ΔAh（C） | LSTM 额外输入最近 60 s 与 300 s 的 ΔAh（由局部 Ah 计算），直接看到近期充放电吞吐 |
| 误差注入 | **关闭**（`perturb_train=false`）：本轮未知初始 SOC 主线不做误差注入 |
| 热启动 | **清空**（`init_lstm_from`/`init_transformer_from` 置空）：冷启动对照从零训练，避免旧权重带入文件起点先验 |
| 窗口 | 长窗 300 s、短窗 60 s（1 Hz 下 300/60 点）；首出 `L+K-2=358` s |
| 时间清洗 | 按 `Time` 重采样到约 1 Hz（最小间隔 0.5 s），时间差 >60 s 切开，长驻车 >1800 s 切分 |

## 2. 数据

- 来源：`公开数据集/Tesla_Model3_2170/解压数据与工具`（McMaster Tesla 2170 开放数据，V3）。
- 处理后的 episode NPZ 与 manifest **已随仓库提交**（`data/unknown_soc_vit_ah/`），可直接训练/测试；原始 MAT 仅用于重跑 prepare。
- 电芯：`m80`（训练）、`m448-N`（验证）、`m1000`（测试）；`m448`（Ch2）未随包提供。
- 温度：−20、−10、0、10、25、40 ℃。
- 序列：每个行驶循环文件 × 3 个接入比例（0.2/0.5/0.8）生成 episode，每划分约 **180 段**；窗口不跨文件、不跨缺口、不跨长驻车切分边界、**不跨接入点**。
- 输入：`Voltage`、`Current`、`Battery_Temp_degC`，以及**从接入点归零的局部 Ah**，顺序 **V, I, T, Ah**，1 Hz。
- 标签：作者按容量插值得到的 SOC 小数（0～1），只用于监督和评价，不进入特征。
- 归一化：V/I/T 只在 m80 训练集拟合 `robust_minmax`（p0.01–p99.99 截断后 min-max）；Ah 用固定物理范围 `[-1.2, 0.2]`（额定容量比例）。

## 3. 网络与训练

- Transformer：输入 4 维 `[V,I,T,Ah]`；`d_model=16`、2 头、3 层、`d_ff=128`、dropout 0.15、Post-LN、正弦位置编码，读取窗口末端，约 16,273 参数。
- LSTM：输入 8 维 `[V,I,T,Ah,q,anchor,ΔAh_60,ΔAh_300]`，隐藏 64、1 层，末端 FC 64→32→1 输出残差，约 25,217 参数（另含 `H+1→1` 门控头）。
- 物理锚：`anchor[t] = q[0] + a(T)·Ah[t]`（局部 Ah[0]=0）；`a(T)=4.5/C(T)`，C(T) 由 m80 训练集按温度拟合（−20℃ 4.209、−10℃ 4.241、0℃ 4.284、10℃ 4.361、25℃ 4.479、40℃ 4.583 Ah）。冷启动下 q[0] 是接入后首个有效初估，不再隐含文件起点历史。
- `anchor_mode=dual`：`SOC=α·anchor+(1−α)·q+残差`，α 由 `sigmoid(MLP([hidden, |anchor−q|]))` 门控、初始化≈1。
- 两阶段冻结训练；RMSprop、MSE、Transformer batch 1024、LSTM batch 256、Transformer lr 5e-4、LSTM lr 1e-3、最多 400 轮、patience 20、梯度裁剪 1.0。
- 输出 `linear`，不做 sigmoid 截断；`use_physics_anchor`/`use_delta_ah`/`anchor_mode` 可分别配置做消融。

## 4. 文件结构

```text
Transformer_LSTM_SOC_Tesla/
├── config.py                      配置（窗口、状态过滤、接入点比例、局部Ah、锚/ΔAh）
├── configs/tesla_start.json       旧 source_file 边界实验配置（历史留存）
├── configs/tesla_unknown_soc_dual.json  本轮方案 B（未知初始 SOC，access_episode）
├── prepare_data.py                旧：source_file 边界、Ah 从文件段起点积分（历史留存）
├── prepare_unknown_soc.py         新：access_episode、局部 Ah 从接入点归零
├── main.py                        两阶段训练入口（要求 access_episode 边界）
├── test.py                        独立测试入口（含覆盖率统计）
├── plot_results.py                测试曲线与训练 loss 绘图
├── model/                         Transformer、LSTM、训练工具
├── tools/                         数据加载、实验目录、评估、按状态汇总
├── data/unknown_soc_vit_ah/       本轮接入点 episode NPZ 与 manifest（已随仓库提交，可直接训练）
├── data/processed/                旧 source_file 数据（作无 SciPy 回退源，历史留存）
├── docs/                          数据窗口、复现假设、代码复用与运行记录
├── tests/test_pipeline.py         时间对齐、因果性等检查
└── run/train/exp*/                训练产物（服务器训练后生成）
```

## 5. 环境

- 训练/测试：PyTorch（`torch>=2.0`）；数据准备另需 SciPy，绘图需 matplotlib。
- 服务器上可使用现成的 conda 环境（例如 `Transformer_LSTM_SOC`）。

## 6. 数据准备

仓库已自带 `data/unknown_soc_vit_ah/`（access_episode + 局部 Ah，manifest + NPZ 已提交），开箱即可训练/测试，无需在服务器重跑 prepare。

只有需要重新切分/改窗口/改接入比例时才需要重跑（需先把旧目录移走或换 `--output`）：

```bash
python prepare_unknown_soc.py --config configs/tesla_unknown_soc_dual.json
```

生成 `data/unknown_soc_vit_ah/`（access_episode + 局部 Ah）。已有 manifest 会拒绝覆盖。无 SciPy 环境时会回退到 `data/processed`（旧 source_file 数据）重新构造 episode。

## 7. 小规模检查

```bash
python -m unittest discover -s tests -v
python main.py --smoke --config configs/tesla_unknown_soc_dual.json
python test.py --run run/train/exp
```

`--smoke` 用 2 条截短序列、每阶段 1 轮，只验证链路，不能作为精度结果。

## 8. 正式训练、测试、绘图

```bash
python main.py --config configs/tesla_unknown_soc_dual.json --device cuda:0
python test.py --run <RUN_DIR> --device cuda:0
python plot_results.py --test-dir <RUN_DIR>/test
python tools/summarize_predictions.py --test-dir <RUN_DIR>/test
```

`RUN_DIR` 以 `main.py` 打印的为准（例如 `run/train/exp`）。两阶段各最多 400 轮，验证 MSE 连续 20 轮不改善即早停。

## 9. 主要输出

- `config.json`、`environment.json`：参数、环境、数据校验值、`information_boundary`、`feature_set`、窗口秒数。
- `weights/transformer_best.pt`、`lstm_best.pt`：按验证 MSE 选择。
- `transformer_history.csv`、`lstm_history.csv`：逐轮训练/验证 MSE。
- `cache/`：冻结 Transformer 生成的 q 维（附权重 SHA-256）。
- `test*/predictions.csv`：逐点 `case/source/temperature/kind/access_start_row/access_soc/source_row/elapsed_s/reference_soc/transformer_soc/collaborative_soc`，可直接与主线二 A/B/C 做共同点对照（首次出值/早期误差）。
- `test*/metrics.json`、`metrics_by_case.csv`、`metrics_by_time.csv`、`summary_by_kind.csv`、`*.png`。
- 指标单位为百分点（pp），原始预测不裁剪；`metrics.json` 含 `boundary_status`、`information_boundary`、`first_valid_local_target=358`、`coverage_ratio` 等字段。

## 10. 已知限制

1. **窗口秒数未冻结**：300 s/60 s 是本轮实验值；确认后改 `long_window_seconds/short_window_seconds` 并重跑 prepare 即可。
2. **冷启动锚的 Q0 偏差**：`anchor=Q0+a(T)·Ah` 的 Q0 是接入后首个 q，冷启动早期 q 偏差较大时会以常数进入锚；由 dual 混合比例 α 与 LSTM 残差共同修正，但冷端/早期仍是重点观察项。
3. **局部 Ah 与标签同源**：参考 SOC 本身与库仑计量相关，局部 Ah 是其从接入点起的积分；收益部分来自对标签口径的复现，不等于超过一个标定良好的 BMS。
4. **跨电芯泛化**：m80→m448-N/m1000 严格不共享文件，但三颗电芯来自同一台架、同一套测试流程与同一 SOC 计算方式，不等于独立车辆/批次验证。
5. **公开循环有限**：UDDS/HWFET/LA92/US06 属于官方盲测集，本包只有 REORDERED/HWCUST/HWGRADE。
6. **第二阶段 q 为样本内预测**：训练集 q 由冻结 Transformer 在同一训练集上生成，未做折外预测。
7. **未做超参搜索、多种子与更多基线**；所有数字为单次固定配置结果。

论文事实与假设见[复现假设](docs/复现假设.md)，数据与窗口细节见[窗口与数据说明](docs/窗口与数据说明.md)，代码来源见[代码复用说明](docs/代码复用说明.md)，本次运行记录见[运行检查记录](docs/运行检查记录.md)。

## 11. 服务器命令（Linux / conda）

```bash
# 0) 进入项目并激活环境
cd ~/projects/Transformer_LSTM_SOC_Tesla
conda activate Transformer_LSTM_SOC

# 1) 可选：检查依赖
python -c "import torch, numpy; print(torch.__version__, torch.cuda.is_available())"

# 2) 数据已随仓库提供（data/unknown_soc_vit_ah），跳过 prepare。
#    只有改窗口/切分/接入比例时才需重跑（见 §6）。

# 3) 流程自检
python -m unittest discover -s tests -v
python main.py --smoke --config configs/tesla_unknown_soc_dual.json
python test.py --run run/train/exp

# 4) 正式训练（GPU；输出目录看 RUN_DIR 打印，例如 run/train/exp1）
python main.py --config configs/tesla_unknown_soc_dual.json --device cuda:0 2>&1 | tee run_train.log

# 5) 独立测试（把 <RUN_DIR> 换成上一步打印的目录）
python test.py --run <RUN_DIR> --device cuda:0 2>&1 | tee run_test.log

# 6) 绘图与分组汇总（<TEST_DIR> = <RUN_DIR>/test）
python plot_results.py --test-dir <TEST_DIR>
python tools/summarize_predictions.py --test-dir <TEST_DIR>
```

没有 GPU 时把 `--device cuda:0` 改为 `--device cpu`；设备也可以不写，默认 `auto`。
