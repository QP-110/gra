# Spatial Join v2 实验代码方案说明文档

本代码包面向非结构化数据连接论文的实验升级，核心目标是在**严格防泄漏、标签盲审计**的前提下，将原版原型升级为四段式强基线系统：

1. **冻结预训练句向量（`spatial_join_v2/embeddings.py`）**：用 `BAAI/bge-small-en-v1.5`（384 维，支持磁盘 `.npy` + SHA-256 缓存）替代 512 维哈希 TF-IDF。
2. **困难负例残差空间校准（`spatial_join_v2/calibrator_v2.py`）**：零初始化残差网络（`d → 256 → d`，LayerNorm + GELU + L2 归一化），先在冻结向量空间中挖掘 Top-M 高相似异实体困难负例，再用 **InfoNCE 对比损失**推开假近邻，重点提升小 Top-k 预算下的候选召回。
3. **自然分布概率校准与风险受控双阈值（`spatial_join_v2/routing_v2.py`）**：构造 7 维交互特征（原始余弦、校准后余弦、余弦净变化、相对 Top-1 的 margin、倒数排名、数字/型号 Jaccard、词 Jaccard），在独立且**不做负采样**的自然分布校准集 `train_cal` 上执行 Platt Scaling，再在验证集 `val_select` 上以容忍误差 `risk_alpha` 搜索双阈值 $(\tau_l, \tau_h)$，并输出 ECE 与 Reliability Diagram 分箱数据。
4. **标签盲 DeepSeek Pair-UDF 与真实成本账本（`spatial_join_v2/llm_udf.py`）**：将昂贵复核器统一为 Pairwise 语义判定器，支持并发、指数退避重试、Pair 级缓存及可选实体传递闭包去重（Union-Find），所有复核结果先持久化为 JSONL 并记录 SHA-256 哈希，再读取测试标签计分。

---

## 目录结构

```text
spatial_join_v2_kit/
├── README.md
├── requirements.txt
├── spatial_join_v2/
│   ├── __init__.py
│   ├── embeddings.py        # 冻结预训练句向量编码与缓存
│   ├── calibrator_v2.py     # 残差适配器、困难负例挖掘、精确 Top-k/缺口检索
│   ├── routing_v2.py        # 7 维交互特征、GBDT + Platt 校准、ECE、风险受控双阈值
│   ├── llm_udf.py           # DeepSeek Pair-UDF（含缓存/传递闭包）与离线 Mock UDF
│   └── metrics.py           # 候选/决策/质量/成本四层联合审计指标
└── experiments/
    ├── run_e2e_v2.py        # 严格四分片端到端评测与 5 组消融对照（B0–B3 + Ours）
    └── plot_v2_results.py   # 读取 summary_v2.json 生成 3 张论文核心配图
```

---

## 环境安装

```bash
pip install -r requirements.txt
```

> 建议使用 Python 3.10–3.12。无 GPU 时 `bge-small-en-v1.5` 与 256 维残差 MLP 在 CPU 上亦可几分钟内跑完。

---

## 输入数据格式

采用标准 DeepMatcher 目录格式（可直接复用 DBLP–ACM、Walmart–Amazon、Abt–Buy，或将 WDC Products `entity-disjoint` 导出为相同格式）：

```text
data/dblp_acm/
├── tableA.csv   # 必含 id 列及若干属性列（如 title, authors, venue, year）
├── tableB.csv   # 同上
├── train.csv    # 必含 ltable_id, rtable_id, label (0/1)
├── valid.csv    # 同上
└── test.csv     # 同上（推理阶段严禁读取其 label）
```

---

## 快速运行指南

### 第一步：离线 Mock 联调（不消耗 API 费用）

先用 `--udf mock` 跑通全流程，确认数据读取、四分片切分、ECE 下降与双阈值分流比例正常：

```bash
python3 experiments/run_e2e_v2.py \
  --data_dir data/dblp_acm \
  --out_dir results_v2/dblp_acm_mock \
  --top_k 10 \
  --risk_alpha 0.02 \
  --udf mock
```

### 第二步：正式标签盲 DeepSeek Pair-UDF 端到端评测

确认联调无误后，配置 API Key 并在全新未触碰测试集上一次性运行：

```bash
export DEEPSEEK_API_KEY="你的_API_KEY"
python3 experiments/run_e2e_v2.py \
  --data_dir data/dblp_acm \
  --out_dir results_v2/dblp_acm_final \
  --top_k 10 \
  --risk_alpha 0.02 \
  --udf deepseek \
  --deepseek_model deepseek-chat \
  --max_workers 4
```

运行完成后，输出目录将自动保存：
- `summary_v2.json`：完整协议配置、向量哈希、校准前后 ECE、Top-k 召回曲线及 5 组基线的质量与 Token/时延账本；
- `predictions_<variant>.jsonl`：每个变体的逐对远程复核原始记录（带 SHA-256 校验）。

### 第三步：从冻结结果生成论文配图

```bash
python3 experiments/plot_v2_results.py \
  --summary results_v2/dblp_acm_final/summary_v2.json \
  --out_dir results_v2/dblp_acm_final/figures
```

将生成 3 张 220 DPI 配图：
1. `fig_v2_topk_recall.png`：小预算（Top-1/3/5/10/20）下 Raw Embedding 与残差校准的候选召回对比；
2. `fig_v2_calibration_reliability.png`：Platt 校准前后的可靠性曲线与 ECE 对比；
3. `fig_v2_cost_quality_pareto.png`：5 组方案（B0–B3 + Ours）的实测 API 调用次数与端到端 F1 帕累托图。

---

## 5 组内置消融对照说明

| 变体名 | 空间校准 | 概率校准双阈值 | 远程复核 | 验证目标 |
| :--- | :---: | :---: | :---: | :--- |
| `B0_raw_all_llm` | 无 | 无（全量复核） | DeepSeek | 质量上限与 100% 成本基准 |
| `B1_raw_calibrated_route` | 无 | 有 | DeepSeek | 隔离空间校准的独立贡献 |
| `B2_cal_uncalibrated_route` | 有 | 未校准分数 | DeepSeek | 隔离概率校准的独立贡献 |
| `B3_cal_no_llm` | 有 | 单阈值（0.5） | 无 | 验证中间区延迟复核的必要性 |
| `Ours_full` | 有 | 风险受控双阈值 | DeepSeek + 缓存 | 完整系统质量与实测成本收益 |

> **审计提示**：`MockPairUDF` 仅用于工程联调，绝不可将 Mock 跑出的数值写入论文正式表格；正式结果请仅使用 `--udf deepseek` 生成的冻结产物。

---

## 多模态三数据集一键实验指南（文本 PAWS / 图片 Oxford-IIIT Pet / 视频 UCF-101）

新增脚本：
- `experiments/prepare_multimodal_data.py`：统一生成四分片互斥数据（`left.csv`、`right.csv`、各 split 标签 CSV、无标签 `split_members.json` 与 `manifest.json`）。
- `experiments/run_multimodal_v2.py`：同一套流水线跑通文本（BGE + DeepSeek）、图片（CLIP + 双图 VLM）、视频（6 帧 CLIP 均值池化 + 2×2 关键帧故事板 VLM）。

### 1. 文本模态：PAWS 同义改写连接
```bash
python3 experiments/prepare_multimodal_data.py paws --out_dir data/paws_join --max_per_split 1500
python3 experiments/run_multimodal_v2.py --modality text --data_dir data/paws_join --out_dir results_v2/paws_val_mock --eval_split val_select --udf mock
# 正式运行切换为 --udf deepseek（需设置 DEEPSEEK_API_KEY）
```

`--eval_split` 默认为 `val_select`。Mock UDF 禁止用于 `test_blind`；正式盲测先落盘并哈希全部变体预测，再读取测试标签计分。验证集 Mock 结果仅用于联调，不是独立测试结果。

### 2. 图片模态：Oxford-IIIT Pet 同品种连接（37 类猫狗）
```bash
python3 experiments/prepare_multimodal_data.py oxford_pet --raw_dir data/raw_pet --out_dir data/pet_join
python3 experiments/run_multimodal_v2.py --modality image --data_dir data/pet_join --out_dir results_v2/pet_val_mock --eval_split val_select --udf mock
# 正式运行切换为 --udf vlm --vlm_base_url https://api.openai.com/v1 --vlm_model gpt-4o-mini（需设置 VLM_API_KEY）
```

### 3. 视频模态：UCF-101 同动作事件连接
```bash
# 先将 UCF-101 解压至 data/UCF-101（每个动作类一个子文件夹）
python3 experiments/prepare_multimodal_data.py ucf101 --raw_dir data/UCF-101 --out_dir data/ucf101_join --num_classes 15 --max_per_class 50
python3 experiments/run_multimodal_v2.py --modality video --data_dir data/ucf101_join --out_dir results_v2/ucf101_val_mock --num_frames 6 --eval_split val_select --udf mock
# 正式运行切换为 --udf vlm（内部自动为每段视频生成 2x2 关键帧故事板送入多模态 VLM）
```

跑完后同样使用 `experiments/plot_v2_results.py --summary results_v2/<run>/summary_v2.json --out_dir results_v2/<run>/figures` 直接输出三张论文配图。
