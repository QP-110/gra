# 实验与代码真值交接

本交接文档只引用 `spatial_join_v2_kit/` 内的代码和结构化结果。论文源稿、草稿、PDF 和验收报告未由本轮修改。涉及真实 VLM 的工作全部复用已落盘响应，本轮新增外部 API 调用数为 0。

## 代码变更索引与定义

| 文件 | 位置 | 变更与供正文引用的定义 |
|---|---:|---|
| `spatial_join_v2_kit/experiments/run_pet_real_vlm_sample.py` | `offline_recompute_estimates()`，约 422 行起 | 保留原 200 条 JSONL，按已记录抽样设计重建纳入概率，以 Horvitz–Thompson 加权估计 Review 区 TP/FP/FN；分别计算候选级和全数据级端到端指标，区间采用 Poisson(1) multiplier bootstrap。核心字段为 `review_sample_metrics`、`candidate_level_e2e_estimate`、`full_dataset_e2e_estimate`、`mock_oracle_upper_bound`。 |
| `spatial_join_v2_kit/spatial_join_v2/routing_v2.py` | `select_dual_thresholds()` 104 行起；`clopper_pearson_upper()` 147 行起；`select_dual_thresholds_ucb()` 182 行起 | 经验与 UCB 风险统一为候选总体的 FNR/FPR。低阈值拒绝的风险是 `FN_reject / N_positive`，高阈值接受的风险是 `FP_accept / N_negative`。Clopper–Pearson 单侧上界为 \(U(k,n,\delta')=\mathrm{Beta}^{-1}(1-\delta'; k+1,n-k)\)，`n=0` 或 `k=n` 时取 1。阈值网格有 \(|G|\) 个唯一点，两组阈值共用 Bonferroni 校正 \(\delta'=\delta/(2|G|)\)。阈值带交叠则使用 `(-1, 2)`，所有概率路由到 Review。 |
| `spatial_join_v2_kit/experiments/run_phase2_ucb_routing.py` | `fit_one()` 与 `main()` | 在 `train_fit/train_cal` 上训练校准与 Platt scorer，阈值只由 `val_select` 概率确定。Platt 概率和盲测预测均逐 seed 落盘并记录 SHA-256，随后才读取 `test_blind.csv`。5 seeds 为 `[11,29,47,83,101]`，零 API 调用。 |
| `spatial_join_v2_kit/spatial_join_v2/calibrator_v2.py` | `train_calibrator()` 74 行起；负例权重约 228–246 行 | 对 batch 第 \(b\) 个 anchor 的动态负例 raw cosine 平均值 \(\bar{s}_b\)，`fn_debiased=True` 时权重为 \(w_b=[1+\exp(\mathrm{clip}((\bar{s}_b-0.8)/0.03,-20,20))]^{-1}\)。每样本交叉熵为 \(\ell_b\)，训练目标为 \(\frac{1}{B}\sum_b w_b\ell_b+\lambda_{reg}L_{anchor}\)。未启用该选项时权重为 1。 |
| `spatial_join_v2_kit/experiments/run_real_ann_benchmark.py` | 合成数据、索引与查询计时函数 | 合成数据以 128 个球面中心为簇中心，叠加 `sigma=0.05` 高斯扰动并 L2 归一化。计时分开记录数据生成、`idx.add()`、纯建索引 RSS 增量、精确搜索、HNSW 查询延迟。真实向量检索将查询与索引底库分离以排除 self-match。 |
| `spatial_join_v2_kit/experiments/audit_clean_b1_offline.py` | Clean B1 重算及 Bootstrap 汇总 | 对 B0/B1/B2/Ours/Clean B1 输出对称路由计数、分类指标和缓存账本，并以 pair-level paired bootstrap 比较 Ours 与 Clean B1。新增 pair 只使用既有 union JSONL，不调用 API。 |
| `spatial_join_v2_kit/experiments/run_text_calibrator_boundary.py` | 全文件 | DBLP–ACM、PAWS 的轻量候选召回/校准诊断，比较 transductive、inductive、`fn_debiased`，零 API；不是完整端到端 LLM 实验。 |
| `spatial_join_v2_kit/spatial_join_v2/llm_udf.py`、`spatial_join_v2_kit/experiments/analyze_thesis_ch5.py` | 延迟汇总 | 统一采用 `numpy.quantile(..., method="linear")` 计算 P50/P95/P99，并在分析结果记录方法。 |
| `spatial_join_v2_kit/experiments/render_thesis_figures.py` | `render_ucb()`、`render_ann()`、`render_error_counts()` 等 | 修正 UCB/ANN 新 schema 绘图、ANN 规模刻度、误差分解图字段；绘图产物留在 kit 内。 |
| `spatial_join_v2_kit/experiments/audit_thesis_release.py` | 算法计数及裸百分号检测 | 算法统计限定真实 `algorithm` 环境，避免把 `algorithmic` 子环境重复计数；正文行裸 `%` 检查排除注释行并识别未转义百分号。此处仅修正脚本并做静态验证，本轮没有运行会重编译论文的总审计。 |

具体行号可随后续提交变化，以上函数名可直接定位。实验运行命令、版本和种子均写入对应 JSON 的 `protocol` 或顶层字段。

## 旧值到新值

| 项目 | 旧值 | 新值与真值字段 |
|---|---|---|
| Pet Review 样本指标 | 200 条准确率/F1 为 `0.8400/0.8049`，原样本响应有效 | 数值保持不变。`results_v2/pet_real_vlm_sample/pet_real_vlm_summary.json` → `review_sample_metrics.{accuracy,precision,recall,f1,tp,fp,fn,count,prompt_tokens,completion_tokens,total_tokens,latency_ms_p50,latency_ms_p95,latency_ms_p99}`。 |
| Pet 候选级 E2E | 原估计 F1 `0.8094`，95% CI `[0.7924,0.8263]` | 加权 F1 `0.7724448`，95% CI `[0.6477641,0.8877369]`。字段 `candidate_level_e2e_estimate.{f1,bootstrap_95ci.f1}`。分母为 2,220 个候选，875 个候选内 GT 正例。 |
| Pet 全数据 E2E | 原字段未计入候选外与自动拒绝漏失，F1 `0.8094` | 加权 F1 `0.6123102`，95% CI `[0.5023673,0.7154265]`。字段 `full_dataset_e2e_estimate.{f1,bootstrap_95ci.f1}`。分母为全测试集 1,332 个真实正例，包含 457 个候选外 FN 与 37 个 AutoReject FN。 |
| Pet Mock Oracle | 错误的 Review Oracle `F1=1.0` | `mock_oracle_upper_bound.full_dataset_alpha_0.05.f1=0.7723502`；所有候选均可 Review 的理想上界 `full_dataset_all_candidates_reviewed.f1=0.7929316`。候选级 alpha=.05 Oracle `candidate_level_alpha_0.05.f1=0.9784005`。 |
| UCB 输入概率 | 旧 `summary.pre_platt_fix.json` 采用 `(raw_cos+1)/2` | 新 `summary.json` 的 `protocol.score_source` 为自然分布 sigmoid Platt 校准概率，逐 seed `val_select` 文件和盲测预测文件均有 SHA-256。 |
| UCB/经验风险定义 | 旧版风险定义和概率源不统一 | 两者现在均用 `FNR=FN_auto_reject/N_positive`、`FPR=FP_auto_accept/N_negative`；FOR 只作为独立诊断字段。详见 `results_v2/phase2_ucb_routing/summary.json` → `protocol.risk_definitions`。 |
| UCB α=.05 违约 | 旧结果使用 raw-cos 映射，不能与修正版直接等值比较 | 新值如下；字段为每数据集 `grid.0.05.empirical` 与 `grid.0.05.ucb.0.05`。违约数以 5 个 seed 为分母。 |
| UCB α=.05 阈值与 ReviewRate | 无 Platt 对照的可比真值 | 新值为各 seed 均值，字段 `review_rate.mean`、`accept_fpr.mean`、`reject_fnr.mean`、`tau_l.mean`、`tau_h.mean`，标准差在相同字段的 `sample_std`。 |
| FAISS 500k 原计时 | `build_time_s=86.2462`、RSS 增量 `2371.0938 MB`，混入生成与其他步骤 | 纯 `hnsw_build_time_s=82.7463 s`、`hnsw_index_rss_delta_mb=934.3359 MB`；另记 `data_gen_time_s=4.1382 s`、`exact_search_time_s=0.3161 s`。字段见 `results_v2/real_ann_benchmark/ann_benchmark_summary.json` → `rows[]`。 |
| FAISS 500k Recall@10 / QPS | Recall 为 `.7734/.8938/.9938/.9984`；旧 QPS `.2514/.1628/.1036/.0731` 万 | Recall 相同；重测 QPS 为 `2242.0818/1520.2334/977.9174/671.6156`，对应 `efSearch=32/64/128/256`。延迟 P50/P95/P99 位于同一 row 的 `hnsw_query_latency_ms`。 |
| Clean B1 对照 | `summary.pre_symmetric_fields.json` 未提供完整对称路由与缓存字段 | 新摘要在每个 dataset 下 `comparison_variants.{B0,B1,B2,Ours,Clean_B1}` 包含 TP/FP/FN、三区计数、F1/P/R 和 token ledger；`paired_bootstrap_ours_vs_clean_b1.ci95.f1` 给出配对区间。 |
| Clean B1 新 pair 调用 | 需确认是否需新增 API 请求 | DBLP–ACM `review_cache.missing_pairs=0`（952/952 命中），PAWS `missing_pairs=0`（3072/3072 命中）；`external_api_calls=0`。 |
| PAWS 延迟分位数 | 索引法约 `615.08 ms` | NumPy linear quantile 为约 `615.22 ms`，方法写入 `analysis_outputs/ch5_analysis.json` 对应 latency 字段的 `quantile_method`。 |
| 论文审计脚本算法数 | 正则统计为 6 | 修正后仅统计 `algorithm` 环境，静态计数为 3；没有运行论文编译链或改写审计报告。 |

UCB α=.05 的五种子结果：

| 数据集 | 方法 | ReviewRate | Accept FPR | Reject FNR | 违约数/5 | \(\tau_l\) 均值±样本标准差 | \(\tau_h\) 均值±样本标准差 |
|---|---|---:|---:|---:|---:|---:|---:|
| Pet | Empirical | 0.9295 | 0.0285 | 0.0326 | 0/5 | 0.4620 ± 0.0000 | 0.5980 ± 0.0000 |
| Pet | UCB δ=.05 | 0.9645 | 0.0139 | 0.0185 | 0/5 | 0.4510 ± 0.0000 | 0.6169 ± 0.0000 |
| DBLP–ACM | Empirical | 0.0705 | 0.0445 | 0.0518 | 5/5 | 0.2900 ± 0.0000 | 0.4000 ± 0.0000 |
| DBLP–ACM | UCB δ=.05 | 0.0853 | 0.0392 | 0.0180 | 0/5 | 0.2150 ± 0.0000 | 0.4081 ± 0.0000 |
| PAWS | Empirical | 0.2877 | 0.0603 | 0.0498 | 5/5 | 0.1800 ± 0.0000 | 0.4700 ± 0.0000 |
| PAWS | UCB δ=.05 | 0.3317 | 0.0529 | 0.0226 | 5/5 | 0.1400 ± 0.0000 | 0.4790 ± 0.0000 |

四位小数只是显示舍入，精确值可由 JSON 的 per-seed 行复算。DBLP–ACM/PAWS 出现不同 seed 的相同预测哈希，符合 `best_epoch=0` 导致校准器保持零初始化恒等路径的情形，但这也意味着它们的跨 seed 方差不能被误读为独立模型波动估计。

Clean B1 的核心结果字段位置为 `results_v2/clean_b1_audit/summary.json`：DBLP–ACM Clean B1 F1 `0.6268`，Ours−Clean B1 配对 95% CI `[-0.0046905,0.0033839]`；PAWS Clean B1 F1 `0.4623`，Ours−Clean B1 CI `[-0.0178760,-0.0071640]`。这些结果不支持宣称 Ours 在两个任务均优于 Clean B1。

## 更新/生成的图表

| 文件 | 表达的内容 |
|---|---|
| `spatial_join_v2_kit/results_v2/real_ann_benchmark/fig_ann_scaling.png` | FAISS HNSW 在合成扩展规模上的延迟/吞吐与 Recall@10 权衡，包含 500k 刻度。 |
| `spatial_join_v2_kit/results_v2/phase2_ucb_routing/fig_ucb_violation_rate.png` | Empirical 与 UCB 在三个数据集上的五种子测试风险违约率。 |
| `spatial_join_v2_kit/analysis_outputs/figures/fig_ucb_violation_rate.png` | UCB 汇总图的分析目录副本。 |
| `spatial_join_v2_kit/analysis_outputs/figures/fig_ann_scaling.png` | FAISS HNSW 扩展性图的分析目录副本。 |
| `spatial_join_v2_kit/analysis_outputs/figures/fig5-v2-cal-bin-counts.png` | 校准可靠性图的分箱样本数。 |
| `spatial_join_v2_kit/analysis_outputs/figures/fig5-v2-deepseek-latency-cdf.png` | 缓存 DeepSeek 响应延迟分布。 |
| `spatial_join_v2_kit/analysis_outputs/figures/fig5-v2-error-decomp-bars.png` | DBLP–ACM、PAWS 的 TP/FP/FN/AutoReject 分解。 |
| `spatial_join_v2_kit/analysis_outputs/figures/fig5-v2-pet-5seed-curves.png` | Pet 校准消融的五种子曲线。 |
| `spatial_join_v2_kit/analysis_outputs/fig_error_counts_tp_fp_fn_autoreject.png` | 误差分解图，明确呈现 TP/FP/FN 与 AutoReject。 |

## 结论边界

**可复现支持的结论**

- Pet 原 200 条 Review 实测记录及其 token/延迟账本保持不变，SHA-256 为 `75e9ae4f678b196d9de9e824c4ba5f17fbad53b9bdc90e70ce23e1ac1fba7a02`。加权推断必须使用 `candidate_level_e2e_estimate` 或 `full_dataset_e2e_estimate`，不可沿用旧的 `.8094` 端到端点估计。
- Pet 全数据 Oracle 上界受 457 个候选外正例和 37 个 AutoReject 正例约束。以当前 alpha=.05 路由条件计算，全数据 F1 上界为 `.7724`；全候选可 Review 时的理想上界为 `.7929`。
- FAISS `IndexHNSWFlat` 在 500k 的召回随 `efSearch` 增大而提升，Recall@10 从 `.7734` 增至 `.9984`，吞吐从约 2242 QPS 降至约 672 QPS。该基准使用聚类流形合成数据，不能直接推断真实生产索引的吞吐。
- 候选级风险采用正确的正/负类别总量分母、Platt 输入与 Bonferroni 同时置信上界。当前五种子测试中 DBLP–ACM 的 UCB 违约为 0/5，PAWS 仍是 5/5，不能声称 UCB 对所有数据集均实测满足 alpha 风险。

**论文需披露的局限**

- Clean B1 在 PAWS 上的 F1 高于 Ours，且 Ours−Clean B1 的配对区间为负；DBLP–ACM 的区间跨 0。不得声称 Clean B1 被 Ours 普遍超过。
- DBLP–ACM、PAWS 文本候选召回接近饱和，轻量边界诊断只能说明当前 Top-k 召回曲线几乎不变，不能替代端到端 inductive 与假负例抑制的多 seed 主实验。`fn_debiased` 诊断在 `results_v2/text_calibrator_boundary/summary.json`，不产生外部 API 成本。
- Pet Anchor 消融的五种子均值/方差应以 `phase2_calibrator_ablation` 原始 JSON 为准。仅有 R@10 均值差异不足以声称 Anchor 带来统计显著提升。
- Pet VLM 仅在 Review 区 200 对抽样上实测，端到端是设计加权估计并有较宽置信区间；不能写成全量 Pet 真实 VLM 端到端评测。
- UCB 的 Clopper–Pearson 约束用于 `val_select` 上的阈值选择。`test_blind` 的实际违约率是独立评估值，不构成其统计保证。该实现对 2×网格阈值采用 Bonferroni 校正，但五种子不是新的独立外部数据集。
- ANN 合成扩展仅用 384D 文本缓存分布生成；FAISS 内存增量为进程 RSS 测量值，受系统其他内存活动影响。报告中应保留指标字段定义和生成参数。

## 验证状态与复算入口

- 单元测试：`python -m unittest discover -s spatial_join_v2_kit/tests -v`，9 项通过。
- UCB 离线重跑：`python spatial_join_v2_kit/experiments/run_phase2_ucb_routing.py`，15 个数据集-seed 组合，API 调用数 0；seed 相同预测警告已记录为诊断信息。
- 图表更新：调用 `render_thesis_figures.render_ucb()`，输出至 kit 内路径；ANN 图由 `run_real_ann_benchmark.py` 结果生成。
- Pet 估计：`python spatial_join_v2_kit/experiments/run_pet_real_vlm_sample.py --offline-recompute`，仅读现有预测 JSONL 和真值文件，不发 API 请求。
- ANN 真值：`results_v2/real_ann_benchmark/ann_benchmark_summary.json` 与同目录 `summary.json`；前者包含环境、FAISS 版本、参数、生成方式、分阶段计时及逐 efSearch 行。
