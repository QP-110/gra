# 硕士学位论文盲审报告

**评审对象**：`_thesis_review_bundle_stage/zjuthesis/thesis_original.pdf`、对应 TeX 源稿、同步草稿、`spatial_join_v2_kit/` 实现与结果文件。  
**评审方式**：只读核查，未修改论文、代码、图表、结果 JSON 或验收文件。结论以仓库现有材料为限，缺少证据处标为“无法从现有材料确认”。

## 一、盲审总评与打分

论文研究非结构化对象连接中候选覆盖、概率判定与昂贵复核成本之间的折中，提出由残差空间校准、候选对打分、Platt 概率校准和双阈值分流组成的连接流程。文本实验覆盖 DBLP–ACM、PAWS，并以 DeepSeek 作为 Pair-UDF；视觉实验使用 Oxford–IIIT Pet 和 CLIP，报告候选召回、校准、路由风险与五种子消融。论文报告了调用量、Token、错误分解和审计字段，也明确说明 Pet 尚无真实 VLM 结果。**但文本实验“先哈希预测、后读取盲测标签”的核心协议主张与当前仓库中的运行脚本直接冲突，且残差正则公式与源码实现不一致。**此外，封面保留模板占位符，训练审计字段与论文叙述不匹配。作为最终稿，这些问题涉及结果可信度和提交规范。

| 评分项 | 分数 |
|---|---:|
| 选题意义 | 12/15 |
| 创新性 | 10/20 |
| 方法严谨性 | 12/25 |
| 实验充分性 | 17/25 |
| 写作与规范性 | 8/15 |
| **总分** | **59/100** |

**建议：重大修改后再审。**盲测协议与结果可复现性问题未修复前，不建议以当前版本进入答辩程序。

### 高危问题

1. **文本盲测标签隔离未被当前脚本支持。**`spatial_join_v2_kit/experiments/run_e2e_v2.py:123–125` 在推理前读取 `test.csv`，`146–154` 用测试真值计算候选召回，随后才在 `run_variant()` 中落盘预测。与正文 `content_original.tex:447–448, 494–508` 声称的“先预测哈希、后读取标签”冲突。
2. **Anchor 正则公式与代码不一致。**`content_original.tex:362` 中 `lambda_reg` 只乘在 MSE 归一化因子上，没有乘完整误差和；源码 `calibrator_v2.py:176–181` 将其乘在整个 MSE 均值上。见 PDF 第 36 页。
3. **结果 JSON 与当前脚本/默认参数对不上。**DBLP JSON 有 `epochs=5, best_epoch=0` 等训练字段，但当前 `run_e2e_v2.py:142` 调用没有提供 monitor；源码在没有 monitor 时不按 train_cal 做早停。PAWS JSON 记录 `hidden_dim=256`，论文默认描述为 64。见 `results_v2/dblp_acm_test_deepseek/summary_v2.json`、`results_v2/paws_test_deepseek/summary_v2.json` 的 `calibrator_audit`。
4. **封面仍为模板稿。**PDF 第 1–2 页含学生姓名、学号、导师和学院占位值，主文件设 `BlindReview=false`。`THESIS_ACCEPTANCE_REPORT.md` 也列为待填写项。
5. **创新归因偏弱。**五种子 Full 的 R@10 为 `0.6386 ± 0.0122`，w/o Anchor 为 `0.6393 ± 0.0107`，不支持 Anchor 带来召回收益。Naive Adapter 同时改变多个因素，也不能独立归因残差结构、困难负例和早停。

## 二、创新性与工作量横向对标

| 材料 | 可确认规模 | 口径限制 |
|---|---|---|
| 本论文 | 正文 29,665 个中文字符、PDF 82 页、18 图、18 表、3 算法、64 条参考文献。来源 `THESIS_ACCEPTANCE_REPORT.md`“字数和结构统计” | 82 页包括前置页 |
| 侯文武参考论文 TXT | 抽取文本约 107,046 字符 | 不是正文纯中文字符 |
| 段秋阳参考论文 TXT | 约 116,141 字符 | 同上 |
| 田玺参考论文 TXT | 约 109,985 字符 | 同上 |
| 段佳芮参考论文 TXT | 约 188,510 字符 | 同上 |
| 桂鸿浩参考论文 TXT | 约 190,695 字符 | 同上 |

`reference/_text/` 只提供文本抽取文件，没有对应 PDF。五篇参考论文页数、正文纯中文字符数、图表/算法精确数量和版面质量，**无法从现有材料确认**。以上字符数不能与本论文正文中文字符直接视为同口径排名。

本论文第 4 章集中于方法与算法，第 5 章以三数据集实验和协议审计为主，目录见 PDF 第 III 页，正文第 22–56 页。工程工作不算少，但工程协议和结果记录并未形成同等强度的算法创新或因果消融。去掉冻结编码器、GBDT、Platt、双阈值、UDF 并集与哈希审计等成熟部件，剩余主要是轻量残差映射、动态困难负例和 Anchor MSE。论文没有证明新理论性质，也没有拆分证明各组件贡献。按现有证据，可以支撑系统实现与经验评测型工作，算法创新主张偏弱。

## 三、方法与公式严谨性审查

### 残差网络与对比学习

`content_original.tex:350–352` 的残差结构与 `ResidualCalibratorV2.forward()` 基本一致，源码 `calibrator_v2.py:20–39`。源码将 `fc2` 权重和偏置零初始化，保证初始输出等于原向量空间，论文公式没有强调这一性质。

InfoNCE 公式分母由一个正例和 M 个负例组成，与源码拼接正负 logits 后用标签 0 做交叉熵一致，见 `content_original.tex:356–358`、`calibrator_v2.py:169–181`。困难负例排序、排除同一左对象全部已知正例与动态重挖逻辑对应，见 `calibrator_v2.py:40–61, 133–155`。

**必须修正的公式错误**：`content_original.tex:362` 的损失式把 `lambda_reg` 放在归一化因子处，后接误差求和。源码计算是 `cross_entropy + lambda_reg * anchor_reg`，其中 `anchor_reg` 是 q/p/n 误差拼接张量的完整均值。现有公式在数学上未表达源码实际目标，PDF 第 36 页可见。

### Platt、风险阈值与伪代码

`content_original.tex:439–476` 与 `routing_v2.py:96–126` 的不等式基本一致：`p <= tau_l` 自动拒绝，`p >= tau_h` 自动接受，其余 review；低阈值按小到大扫描取最大合格值，高阈值反向扫描并保留最小合格值；阈值冲突时回退低阈值。约束只是在 `val_select` 上有限网格的经验风险，不是总体保证，正文第 476 行已有说明。

| 算法框 | 核查结论 |
|---|---|
| 算法 4.1，PDF 第 37 页，TeX 365–385 行 | 训练逻辑框架与源码一致，但训练 JSON 和当前调用参数不一致，早停描述须根据实际运行入口核实。 |
| 算法 4.2，PDF 第 42 页，TeX 450–474 行 | 阈值扫描方向和 `<=`/`>=` 边界与 `routing_v2.py:96–126` 一致。 |
| 算法 4.3，PDF 第 44 页，TeX 514–529 行 | 伪代码写明并集、落盘、哈希后读测试标签，但 `run_e2e_v2.py` 的文本路径不符合该顺序。 |

## 四、实验设计、公平性与结论边界

### 防泄漏协议

Pet 冻结确认脚本协议相对清楚：`experiments/confirm_pet_blind.py` 先写入并哈希无标签预测，再打开 `test_blind.csv`；结果 JSON 有 `real_vlm_called=false`、`test_blind_csv_open_count=1`。然而文本路径中 `run_e2e_v2.py:123–125` 先读测试正例，`146–154` 用其计算候选召回，`179–184` 再使用测试标签集合构造候选分片。故当前仓库代码无法支持文本实验“全程标签盲”的强表述。已有 JSONL 产物不能单独证明运行过程遵守论文声称的时序。

### 指标口径与统计

- ReviewRate 以本变体候选数为分母，DBLP `957/6355=0.1506`，PAWS `3292/7500=0.4389`，与摘要一致。
- Token Savings 以 B0 输入加输出 Token 为分母，DBLP 85.0227%，PAWS 56.2424%，见 `content_original.tex:891` 和结果 JSON。它不是账单金额节省。
- PAWS Bootstrap `n_pairs=10954`，union JSONL/Token 账本 `n=10953`。正文说明额外一个是没进入 Top-5 union 的 test 正例键，见 `content_original.tex:863, 1230`。说明合理，但表注最好明确此键不产生 API 请求。
- Bootstrap 为 pair-level，B=2000、seed=42。左右对象共享造成 pair 依赖，当前没有按对象聚类重采样对照。因此区间仅表示固定 pair 总体的经验波动，不能外推跨划分泛化。

### Anchor、Mock Oracle、基线

Anchor 消融中 Full R@10 低于 w/o Anchor 0.0007，标准差约为均值差的十余倍，见 `content_original.tex:1086–1090`、`results_v2/pet_ablation_5seeds/ablation_summary.json`。论文不应把 Anchor 写成召回提升来源；“防漂移”也缺少单独漂移指标。Naive Adapter 同时改变多个训练选项，无法支持各组件的独立归因，见 `content_original.tex:1170`。

Pet 真实 VLM 结果被正文限定为未调用，摘要也明确说不是端到端 F1；但摘要数值段仍容易让快速阅读者把 Pet 与文本实验看成同一端到端链路。建议 Pet 数值句直接开头标注“离线候选召回/理想 Mock Oracle 上界”。

B0–B3 与 Ours 的定义见 `content_original.tex:649–663`。B3 无 UDF 且固定 0.5，不是同预算可部署基线。PAWS Ours 比 B1 多 118 次 review，Token Savings 低于 B1（56.24% 对 57.83%），F1 配对差约 `4.52e-6`，CI `[-0.00441, 0.00443]` 跨零。论文只能说召回点估计提高、成本增加、是否值得依赖应用风险偏好，不能声称整体优于 B1。

## 五、数字与交叉一致性审计

| 指标/数据 | 摘要/正文定位 | 图表定位 | 代码/JSON 真值 | 一致性及风险 |
|---|---|---|---|---|
| PDF 页数、图/表/算法 | 验收报告“字数和结构统计” | PDF 图表目录 | 82 页、18 图、18 表、3 算法 | 一致；编译成功不等于协议正确 |
| DBLP 分片 | `content_original.tex:629–632` | 表 5.1 | train_fit 5934/1066；train_cal 1483/266；val/test 各 2473/444 | 一致 |
| PAWS 分片 | `content_original.tex:633–636` | 表 5.1 | val 682/682、15000 候选；test 664/664、7500 候选 | 一致；val top-k=10、test top-k=5 |
| Pet 分片 | `content_original.tex:637–640` | 表 5.1 | fit 1480；cal/val/test 各 1332；候选 2220 | 一致；正例定义需与实例级匹配区分清楚 |
| DBLP Ours TP/FP/FN | `content_original.tex:746–768, 1166` | 表 5.2、图 5.4 | 436/513/8；F1 .6260、P .4594、R .9820 | 一致；比 B0 的 recall 低 |
| DBLP B0 TP/FP/FN | 表 5.2 | 表 5.2、图 5.4 | 444/595/0；F1 .5988 | 一致 |
| DBLP 路由计数 | 摘要、`content_original.tex:746–768` | 表 5.2、图 5.4 | reject 5398、review 957、accept 0 | 一致；ReviewRate .1506 |
| DBLP Token savings | 摘要、`content_original.tex:742, 824` | 表 5.2、图 5.3、5.5 | .850227 | 一致；不是金额节省 |
| DBLP ECE、R@3 | 摘要、`content_original.tex:742, 824` | 图 5.1–5.2 | ECE .02722→.01170；raw BGE Top-3=1.0000 | 一致；空间增益已近饱和 |
| PAWS Ours TP/FP/FN | 摘要、`content_original.tex:844–861, 1166` | 表 5.3、图 5.4 | 639/1539/25；F1 .4497、P .2934、R .9623 | 一致 |
| PAWS ReviewRate/Token savings | 摘要、`content_original.tex:836, 1228` | 表 5.3、图 5.8 | review 3292/7500=.4389；Ours .562424；B1 .578345 | 一致；Ours 成本略高于 B1 |
| PAWS ECE/R@5 | 摘要、`content_original.tex:838, 1220` | 图 5.6–5.7 | ECE .05295→.04318；R@5=.9985 | 一致；F1 无显著优势 |
| PAWS Bootstrap | `content_original.tex:791, 1228, 1230` | 表 5-bootstrap | Ours-B0 F1 delta −.000527，CI [−.002847,.001292]；Ours-B1 delta .0000045，CI [−.004413,.004428] | 一致；两 CI 跨零 |
| PAWS 10954/10953 | `content_original.tex:863, 1230` | Bootstrap 表 | bootstrap 10954；union/API 10953 | 已解释；额外键非请求 |
| DBLP latency/token | `content_original.tex:819` | 图 5.5 | n=6355；input token 均值/中位数/P95/max=136.11/133/177/327；延迟=352.08/338.94/504.45/1240.96 ms | 一致；是 union，不是 Ours 单策略 |
| PAWS latency/token | `content_original.tex:838, 895` | 图 5.5 | n=10953；input token=110.75/110/130/177；延迟=391.91/372.27/615.22/1846.88 ms | 一致；是 union |
| Pet R@10/R@20 | 摘要、`content_original.tex:1116–1123` | 表 5.7、图 5.16 | raw/cal R@10 .4617/.6569；R@20 .6186/.8281 | 一致；仅候选层 |
| Pet 自动拒绝风险 | `content_original.tex:1123` | 表 5.5/5.7 | alpha=.05/.15 错误率 .0423/.1349，accept=0 | 一致；经验比例非总体保证 |
| Pet 五种子 R@10 | 摘要、`content_original.tex:1086–1090` | 表 5.6、图 5.15 | w/o Anchor .6393±.0107；Full .6386±.0122 | 一致；不支持 Anchor 召回收益 |
| 案例 ID/文本 | `content_original.tex:1149–1162` | 表 5-case | 四行对应 `(472,226)`、`(726,649)`、`(2,1145)`、PAWS `test_blind_L_112/test_blind_R_112` | 一致；文本截断仅作例示 |
| 训练审计字段 | 摘要、第 4 章 | 表 5.6 | DBLP epochs=5/best_epoch=0；PAWS hidden_dim=256/epochs=30；当前 runner 无 monitor 参数 | **与当前源码/描述冲突，需溯源** |
| 封面字段 | PDF 第 1–2 页 | 封面 | 模板占位字段，`BlindReview=false` | **不合格** |

整体上，摘要、正文表格与 `ch5_analysis.json` 的主结果多能对上；核心风险是训练结果如何由当前代码产生，以及文本盲测的实际执行顺序。

## 六、图表、排版、引用与写作硬伤

验收报告称连续编译两次成功、82 页，无未定义引用或 citation；但日志仍有明显溢出：`thesis_original.log:1642, 1647, 1659` 有超宽段落，最大 `249.73376pt`；`1772–1821` 对应特征表多处超宽；`1995, 2004, 2020` 有 overfull vbox，最大约 `272.97pt`。特征设计表源位置为 `content_original.tex:415–434`。图表坐标轴、单位、图例等 18 图逐张人工视觉核查，**无法从现有材料确认**；编译通过不等于视觉合格。

参考文献数量为 64，日志没有未定义 citation。仓库缺少逐条外部书目信息核验材料，文献真实性、引用语境和页码格式是否全对，**无法从现有材料确认**。

写作风险包括：第 2 章 2.5–2.10 连续出现比较维度、分析框架、目标区别、指标、可检验表述和矩阵规则等小节，若无对应新增分析容易显得重复；第 5、6 章多次重述 Anchor 无显著增益、PAWS 负收益与 Pet 无真实 VLM，见 `content_original.tex:1170–1187, 1220–1230`；“保形正则”容易被理解为 conformal prediction，而实际是 identity/anchor MSE；摘要“实际调用 957 次”需明示是单策略 review，不是五变体 union API 总数。

## 七、答辩委员会尖锐追问

| 问题 | 考察点 | 当前最稳妥的回答边界与证据 |
|---|---|---|
| 1. 去掉成熟组件后，独立算法贡献是什么？ | 创新性 | 残差校准与困难负例组合；没有理论新性质证明，组件归因不足。`content_original.tex:350–388, 1170` |
| 2. 为什么 runner 在盲测前读了 test 标签并用它算 R@K？ | 盲测真实性 | 当前脚本不支持全流程盲测主张，须用真实运行入口和日志澄清。`run_e2e_v2.py:123–154` |
| 3. DBLP JSON 的 `best_epoch=0, epochs=5` 如何产生？调用传了 monitor 吗？ | 复现 | 当前 runner 未传 monitor。`run_e2e_v2.py:142`、`calibrator_v2.py:64–86, 190–210` |
| 4. Anchor 系数在损失函数中究竟乘在哪里？ | 数学/实现一致性 | 代码乘完整 MSE 均值，论文公式位置有误。`content_original.tex:362`、`calibrator_v2.py:176–181` |
| 5. w/o Anchor R@10 更高，Anchor 的收益是什么？ | 过度归因 | 不能声称提升召回；防漂移尚无单独漂移指标。`content_original.tex:1086–1090, 1220` |
| 6. PAWS Ours 多 118 次 review、Token Savings 更低，为何值得部署？ | 负收益边界 | 召回点估计提高但 F1 CI 跨零，需应用级风险成本函数；论文当前未定义。`content_original.tex:1228, 1187` |
| 7. Pet 哪些结果来自真实 VLM？ | Mock Oracle 边界 | 没有。`real_vlm_called=false`，候选召回/Mock Oracle 不是端到端 VLM F1。Pet JSON 与 `content_original.tex:1102, 1226` |
| 8. alpha=.02 是否保证真实风险不超过 2%？ | 风险保证 | 不是，只是验证集有限网格经验约束。`content_original.tex:439–476` |
| 9. PAWS bootstrap 10954 为什么比 union 10953 多一个？ | 分母 | 多出的一个是未进入候选 union 的测试正例键，不是 API 请求。`content_original.tex:863, 1230` |
| 10. pair bootstrap 是否忽略共享端点依赖？ | 统计显著性 | 当前没有对象级聚类 bootstrap，对外推保持保守。`ch5_analysis.json` B/n_pairs 字段 |
| 11. B0–B3 是否公平？ | 对照设计 | B3 不调用 UDF、固定 0.5，不是同预算可部署基线；B1 是更直接的路由对照。`content_original.tex:653–663` |
| 12. “957 次实际调用”是不是账户 API 总调用？ | 成本口径 | 是 Ours 单策略 review 数，五策略 union 为 6355；Token Savings 也不等同账单。`content_original.tex:705, 1168` |

## 八、返修清单

### P0：送审/答辩前必须解决

1. **封面字段与盲审状态**。PDF 第 1–2 页、`thesis_original.tex` class 参数。替换姓名、学号、导师、学院等占位内容，按院系要求处理 `BlindReview`；验证最终 PDF 首页无占位文本。
2. **文本盲测协议**。修正或解释 `run_e2e_v2.py:123–154, 179–184` 与论文 `content_original.tex:447–448, 494–508` 的冲突。验证推理不加载测试标签、不计算测试标签依赖统计；预测落盘哈希后由独立评分程序单次读标签，并保留日志和哈希。
3. **结果 JSON 溯源**。针对 DBLP `best_epoch/epochs`、PAWS `hidden_dim` 差异，用明确源码版本与命令重跑，令审计字段与文稿完全一致；或提供历史运行代码、配置和版本哈希并说明实际设置。
4. **修正 Anchor MSE 数学式**。确保公式等价于完整 q/p/n MSE 均值整体乘 `lambda_reg`，与 `calibrator_v2.py:176–181` 一致，并重新检查 PDF 第 36 页排版。
5. **环境和文献证据**。补记录实际 CPU/GPU、驱动和依赖版本；逐条核验 64 条文献的作者、题名、venue、年份、页码/DOI 与正文引用。

### P1：强烈建议

1. 摘要区分单策略 review 与多策略 union API 请求，明确 Token Savings 的分母和不等于费用金额。
2. 所有 Pet F1/路由图表标题或表注标出离线 Mock Oracle 上界、未调用真实 VLM；候选召回标为检索层指标。
3. 若要作独立组件归因，逐项开关 Anchor、动态负例与早停，报告同种子配对区间；否则把结论限定为组合方案差异。
4. 增加按左对象/右对象或双向聚类 bootstrap，与 pair bootstrap 对照，说明统计重采样单位。
5. 精简第 2 章 2.5–2.10 及第 5、6 章重复的限制描述，每节保留可核验的新增文献分析、形式化定义或结果。

### P2：排版与表达

1. 处理 `thesis_original.log:1642–1659, 1772–1821, 1995, 2004, 2020` 的 Overfull hbox/vbox；重编译后逐页确认版心和表格。
2. 逐张核查 18 图的坐标轴、单位、图例、字体、正文引用与编号，避免只凭编译日志判定视觉合格。
3. 统一“表示空间校准”和“概率校准”术语；将“保形正则”改为不会误导为 conformal prediction 的 identity/anchor MSE 正则表述。

## 最终判断

论文有较好的审计意识，摘要与正文的多数主结果可以在 JSON 中找到对应值；但审计意识不能替代审计闭环。文本盲测标签加载顺序、训练结果溯源和损失函数公式属于实质问题。在这些问题解决并重新核验前，结论应被视为受限实验报告，不能按已证明标签盲且可复现的方法论文接受。
