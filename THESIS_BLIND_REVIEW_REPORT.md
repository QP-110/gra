# 硕士学位论文盲审报告

## 评审范围与证据规则

评审对象为 `_thesis_review_bundle_stage/zjuthesis/thesis_original.pdf`、源稿、同步草稿、`spatial_join_v2_kit/` 代码与结果、验收报告及 `reference/_text/` 五篇参考论文。本报告只读完成，未修改论文、代码、图表或结果 JSON。所有判断均给出路径、行号、PDF 页码或 JSON 字段。无法由仓库证明的事项标为“无法从现有材料确认”。

## 一、盲审总评与模拟评分

论文研究缺少统一主键的非结构化对象连接，试图同时处理候选覆盖、概率风险分流和昂贵 Pair-UDF 复核。方法由冻结 BGE/CLIP 表示、残差空间校准、动态困难负例、Anchor/Identity MSE、GBDT/Platt 校准、双阈值路由和共享 UDF 并集账本组成。实验覆盖 DBLP–ACM、PAWS 的真实 DeepSeek 复核，以及 Oxford–IIIT Pet 的 CLIP 候选召回和 Mock Oracle 上界分析。结果显示 DBLP–ACM 的文本候选召回已在 Top-3 饱和，PAWS 存在工作量与召回权衡，Pet 没有真实 VLM 端到端结果。论文承认这些边界，但核心算法创新和对象级泛化证据仍不足。

| 评分项 | 得分 |
|---|---:|
| 选题意义 | 12/15 |
| 创新性 | 9/20 |
| 方法严谨性 | 16/25 |
| 实验充分性 | 16/25 |
| 写作与规范性 | 8/15 |
| **总分** | **61/100** |

**最终建议：重大修改后再审。**

### 高危问题

1. **封面仍含模板占位字段。** `thesis_original.tex:4–19` 仍为“学生姓名、学号、指导教师、学院名称、合作导师”，且 `BlindReview=false`。PDF 第 2 页可直接看到这些文字。验收报告也明确承认该问题，`THESIS_ACCEPTANCE_REPORT.md:53–56`。
2. **DBLP–ACM 不是对象隔离划分。** `content_original.tex:639` 披露 train/test 左对象交集 992、右对象交集 978，val/test 左右对象交集 754/752。该结果只能支持 pair-level 随机划分条件，不能支持未见对象泛化。
3. **正式训练把全体对象向量交给困难负例挖掘。** `run_multimodal_v2.py:206–214` 将完整 `raw_a/raw_b` 传入校准器，`calibrator_v2.py:133–151` 每轮在完整右侧对象集合上重挖负例。它不构成测试标签泄漏，但构成 transductive 评测风险，论文没有把它作为正式协议限制。
4. **方法贡献主要是成熟模块组合，组件因果证据不足。** Pet 五种子中 w/o Anchor 的 R@10 为 `0.6393±0.0107`，Full 为 `0.6386±0.0122`，见 `ablation_summary.json:aggregates` 与 `content_original.tex:1036–1045`。Anchor 没有可辨识的召回收益，漂移幅度也未测量。
5. **正文存在表号错引和数字不同步。** PDF 第 70 页表 6.1 仍写“表 5.4、5.7”“表 5.6”“表 5.2、5.3”，而实际表号已顺延。源稿位置为 `content_original.tex:1182–1186`。DBLP Bootstrap Recall CI 也与最新 JSON 不一致，见第五节。

## 二、创新性与工作量横向对标

| 论文 | 中文字符数 | TXT 页数 | 图编号提及 | 表编号提及 | 算法编号提及 |
|---|---:|---:|---:|---:|---:|
| 本论文 | 29,665 | PDF 81 页 | 18 | 18 | 3 |
| 侯文武 | 30,662 | 71 | 77 | 49 | 9 |
| 田玺 | 30,262 | 71 | 50 | 20 | 2 |
| 段秋阳 | 35,481 | 86 | 82 | 28 | 2 |
| 段佳芮 | 40,302 | 85 | 113 | 47 | 7 |
| 桂鸿浩 | 46,125 | 96 | 68 | 63 | 4 |

本论文规模来自 `THESIS_ACCEPTANCE_REPORT.md:11–23`。参考论文统计来自 `reference/_text/`，页数和图表数受 TXT 抽取影响，只能作为近似指标。五篇参考论文的实际参考文献条目数无法仅凭 TXT 可靠确认。本论文参考文献为 64 条，见 `references_original.tex:1–70`。

本论文的工程工作量体现在真实 API 账本、哈希锁定、五种子消融和多数据集运行。去掉这些协议工程后，剩余方法是冻结编码器上的残差适配、动态困难负例、MSE 正则和 Platt 路由。AutoBlock、DIAL 和监督式 blocking 已有相近空间适配思想，论文自己也承认这一点，`content_original.tex:96–100`。没有新的理论保证，文本候选召回已接近饱和，Anchor 消融不支持额外 R@10 收益。因此当前证据适合支撑可审计系统原型，难以支撑强算法首创主张。

## 三、方法与公式严谨性

### 1. 残差网络与 InfoNCE

论文 `content_original.tex:269–279` 与 `calibrator_v2.py:20–37` 一致。`fc2` 权重和偏置零初始化，初始映射等于原始向量空间。InfoNCE 由一个正例、24 个困难负例和温度 `0.12` 构成，源码 `calibrator_v2.py:167–181` 与公式一致。

### 2. 困难负例边界

动态模式每轮重新编码并排序，`calibrator_v2.py:133–151`。当某组负例数量小于 24 时，后续固定形状重排 `calibrator_v2.py:165–169` 可能报维度错误。论文在 `content_original.tex:374` 已承认这一缺陷，但没有修复或单元测试覆盖 1、23 个负例的边界。

### 3. Anchor/Identity MSE

当前公式 `content_original.tex:273–279` 已将 `lambda_reg` 乘在完整归一化 MSE 上，与 `calibrator_v2.py:176–181` 一致。论文把 Anchor 解释为抑制表示漂移，位置为 `content_original.tex:1030–1036`，但没有报告向量位移范数、角度变化或不同 `lambda_reg` 下的稳定性，因此该解释只能作为设计动机。

### 4. 候选生成和路由

候选公式 `content_original.tex:380–394` 与 `calibrator_v2.py:245–286` 一致，代码先取 Top-k，再执行 `s >= 1-r` 过滤。GBDT 在 `train_fit` 拟合，Platt 在 `train_cal` 拟合，`routing_v2.py:56–69`。ECE 实现为十个等宽区间的样本加权误差，`routing_v2.py:72–93`。

双阈值扫描、分母和边界与 `routing_v2.py:96–126` 基本一致。当前伪代码已按源码先判断 `p >= tau_h` 再判断 `p <= tau_l`，`content_original.tex:440–464`。B3 的 `p=0.5` 会落入 accept。历史预测 JSON 没有保存精确概率，因此是否存在受影响样本无法从现有材料确认，`content_original.tex:643`。

### 5. 算法框

| 算法 | 结论 |
|---|---|
| 算法 4.1 | 训练循环、负例重挖和早停与源码一致，少于 M 个负例时存在运行错误，`content_original.tex:351–374`。 |
| 算法 4.2 | 阈值扫描和 `<=`/`>=` 边界与源码一致，`content_original.tex:440–466`。 |
| 算法 4.3 | 哈希后读标签顺序与 `run_multimodal_v2.py:304–372` 一致。传递闭包是 UDF 可选能力，正式运行默认关闭，`llm_udf.py:47–62`。 |

## 四、实验设计、公平性与结论边界

### 1. 防泄漏协议

正式文本入口使用空标签集合构造测试候选，完成五变体预测、JSONL 落盘和 SHA-256 后才读取 `test_blind.csv`，`run_multimodal_v2.py:284–288,309–322,370–374`。Pet 冻结确认同样先写预测再读标签，`confirm_pet_blind.py:230–253`。没有证据表明正式入口在盲测前读取测试标签。

但训练阶段将完整对象向量传入校准器，动态负例在全体右对象中搜索，`run_multimodal_v2.py:206–214`、`calibrator_v2.py:133–151`。这构成无标签测试对象暴露的 transductive 风险。论文只声明标签盲，没有声明该评测设定。

### 2. 指标与统计

`ReviewRate`、`Token Savings`、P/R/F1 和 Candidate Recall 的公式总体与 `metrics.py:18–53`、`content_original.tex:677–685` 一致。PAWS 的 `n_pairs=10954` 与 union JSONL 10953 的差异已清楚解释，`content_original.tex:781–802`。

Bootstrap 实现按 pair 键独立重采样，`analyze_thesis_ch5.py:33–47`，没有按对象或实体簇处理相关性。该 CI 只能描述固定 pair 总体，不能证明对象级或跨划分泛化。

### 3. 消融、Mock Oracle 与基线

Pet w/o Anchor 与 Full 的 R@10 分别为 `0.6393±0.0107` 和 `0.6386±0.0122`，`content_original.tex:1036–1045`。论文没有宣称 Anchor 提高召回，这一点是诚实的，但 RQ2 的独立归因仍不足。

Pet 冻结结果记录 `real_vlm_called=false`，`summary_pet_test_blind.json:protocol`，正文位置为 `content_original.tex:1096–1119`。Pet 结果只能作为候选层、概率层和理想 Mock Oracle 上界，不能解释为真实 VLM F1 或真实费用。

B1、B2、Ours 同时改变候选空间、概率模型和路由。DBLP–ACM 中三者完全相同，`summary_v2.json:variants`。PAWS 中 Ours 比 B1 多 118 次 review，Token Savings 低于 B1，且 F1 CI 跨 0，`content_original.tex:885–887`、`ch5_analysis.json:bootstrap_ours_vs_b1`。论文应继续维持收窄后的结论。

## 五、数字与交叉一致性审计

| 指标 | 正文/图表位置 | JSON/源码真值 | 结论 |
|---|---|---|---|
| PDF 页数 | 验收报告 `:7,46,67,73` | 当前 `pdfinfo` 为 81 页 | 验收报告保留了 82、83、81 页历史记录，应标明最终版本 |
| DBLP B0 | `content_original.tex:751`，PDF 第 55 页 | TP/FP/FN=444/595/0，F1=.5988 | 一致 |
| DBLP Ours | `content_original.tex:755,822` | TP/FP/FN=436/513/8，F1=.6260 | 一致 |
| DBLP ReviewRate | `content_original.tex:752–755` | 957/6355=.1506 | 一致 |
| DBLP ECE | `content_original.tex:736` | .02722→.01170 | 一致，属于 val_select |
| PAWS Ours | `content_original.tex:851–855` | TP/FP/FN=639/1539/25，F1=.4497 | 一致 |
| PAWS Token Savings | `content_original.tex:855,887` | .562424 | 一致，低于 B1 |
| Pet Top-10 Recall | `content_original.tex:1101–1119`，PDF 第 66 页 | .4617→.6569 | 一致，属于候选层 |
| Pet ECE | `content_original.tex:1119` | .32206→.01532 | 一致，属于 test_blind 事后诊断 |
| Anchor 五种子 | `content_original.tex:1036–1045` | .6393±.0107 vs .6386±.0122 | 一致 |
| PAWS 10954/10953 | `content_original.tex:781–802` | 多出的键为未进候选的正例 | 一致 |
| DBLP Bootstrap Recall CI | `content_original.tex:789–798` | JSON 为 `[-0.0320366,-0.0067720]`，正文为 `[-0.0318,-0.0066]` | **不一致，必须重生成** |
| DBLP latency P95 | `content_original.tex:759,826` | summary 为 504.43 ms，analysis 为 504.448 ms | 计算口径未说明 |
| PAWS latency P95 | `content_original.tex:859,891` | summary 为 615.08 ms，analysis 为 615.22 ms | 计算口径未说明 |
| 案例 pair | `content_original.tex:1145–1158` | `case_study.csv` 四行完全对应 | 一致 |

## 六、图表、排版、引用与写作硬伤

最终 PDF 第 2 页仍有模板占位字段。最新日志仍有封面标题 `Overfull \\hbox` 8.33191 pt 和 28.1795 pt，`thesis_original.log:1642,1647`。Pet 图表第 52–53 页已人工核验完整显示，`THESIS_ACCEPTANCE_REPORT.md:71–75`。全部 18 图坐标轴、图例、单位和打印可读性无法从现有材料完全确认。

静态扫描发现以下标签只出现于题注定义，正文没有规范 `\\ref` 引用。图 3.1，图 5.4、5.6、5.7、5.8、5.9、5.11、5.13、5.14、5.15、5.16，以及表 2.1、3.1、3.2、4.1、5.1、5.2、5.3、5.4、5.7、6.1。扫描范围为 `content_original.tex:120–1216`。

第二章 `content_original.tex:174–204` 重复讨论任务对象、真值、成本单位和评价分母。第五、六章重复说明 Anchor 无额外召回收益、PAWS 负收益、Pet 无真实 VLM 和 Token 不等于账单金额，位置为 `content_original.tex:897–918,1008–1030,1135–1203`。必要边界应保留，重复警示应压缩。

64 条参考文献均被源稿引用。`references_original.tex:12` 的 SemJoin 条目缺页码和 DOI，`references_original.tex:64` 的 DeepSeek 技术报告格式与其他条目不统一。条目的真实性、出版状态和引用语境无法仅凭仓库完全确认。

## 七、模拟答辩委员会问题

1. 去掉 GBDT、Platt、UDF 和哈希协议后，独立算法贡献是什么？只能主张组合式空间适配，不能主张新理论或普遍优越性，证据为 `content_original.tex:525,1213`。
2. DBLP–ACM 对象跨分片重复，为什么仍谈泛化？应承认只代表 pair-level 条件，证据为 `content_original.tex:639`。
3. 测试对象向量是否参与困难负例挖掘？代码 `run_multimodal_v2.py:206–214` 支持存在 transductive 风险。
4. Anchor 的实证收益在哪里？只能回答为设计动机，R@10 由 w/o Anchor 略高，证据为 `ablation_summary.json`。
5. PAWS Ours 比 B1 多 118 次 review 且 Token Savings 更低，部署价值是什么？只能按召回偏好解释，不能称全面优于 B1。
6. Pet 哪些数字来自真实 VLM？回答为没有真实 VLM 调用，证据为 `summary_pet_test_blind.json:protocol.real_vlm_called=false`。
7. Token Savings 为什么不能换算费用？当前没有价格、重试计费和生产硬件口径，证据为 `content_original.tex:677–680,1164`。
8. PAWS 的 10954 与 10953 分别是什么？回答为 Bootstrap 总体与 union 请求，额外正例不产生请求，证据为 `content_original.tex:781–802`。
9. DBLP 校准器 epoch 0 已达到 R@10=1.0，训练收益在哪里？只能承认该数据集候选空间已饱和，证据为 `summary_v2.json:calibrator_audit`。
10. B3 的 `p=0.5` 接受还是拒绝？源码先判断 `>= tau_h`，因此接受。受影响样本数量无法确认，证据为 `routing_v2.py:122–126`。
11. Bootstrap 能证明跨划分稳定吗？不能，它只描述固定 pair 总体，证据为 `analyze_thesis_ch5.py:33–47`。
12. 文本候选召回饱和时，空间校准带来什么？主要支撑 Platt 路由的工作量分析，显著候选提升只出现在 Pet 候选层。

## 八、返修清单

### P0

1. **封面字段与匿名设置**。位置为 `thesis_original.tex:4–19` 和 PDF 第 1–2 页。验证标准是最终 PDF 不出现模板占位文字，匿名设置与提交要求一致。
2. **处理 DBLP 对象重叠和 transductive 训练**。位置为 `split_members.json`、`run_multimodal_v2.py:206–214` 和 `content_original.tex:639`。验证标准是补充对象互斥重跑，或明确全文只支持 pair-level/transductive 结论。
3. **修复表 6.1 表号**。位置为 `content_original.tex:1182–1186` 和 PDF 第 70 页。验证标准是表 6.1 的每个证据定位都指向实际 PDF 表格。
4. **同步 Bootstrap CI 和延迟 P95**。位置为 `content_original.tex:789–798,826,859`、`ch5_analysis.json` 和 `summary_v2.json`。验证标准是统一脚本重新生成正文、图表和 JSON，数值逐项一致。

### P1

1. 增加对象级或实体簇级 bootstrap，位置为 `analyze_thesis_ch5.py:33–47`。
2. 增加 Anchor 漂移指标和固定其余条件的组件消融，位置为 `content_original.tex:1030–1045`。
3. 修复困难负例不足时的固定形状重排错误，位置为 `calibrator_v2.py:145–169`。
4. 在每个 ECE 图题和表头中标明 `val_select` 或 `test_blind`。
5. 为全部图表补齐规范正文引用，并校正第 5 章表号映射。
6. 逐条核验 64 篇参考文献，尤其是 2025–2026 年条目。

### P2

1. 消除封面标题 Overfull hbox，位置为 `thesis_original.log:1642,1647`。
2. 压缩第五、六章重复的限制性说明。
3. 统一源稿表标签命名，使标签与实际章节表号一致。

## 结论

当前稿件具备较完整的工程实现、审计日志和结果披露，正式盲测的标签读取顺序也有代码证据支持。封面占位、表号错引、数字不同步、DBLP 对象级协议缺陷和方法创新归因不足，任何一项都可能在盲审或答辩中触发实质性追问。建议完成全部 P0 项，并至少完成对象隔离说明、统计口径统一和 Anchor 归因收窄后，再提交外审。
