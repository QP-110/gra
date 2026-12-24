# 硕士学位论文盲审报告

**评审对象**：`_thesis_review_bundle_stage/zjuthesis/thesis_original.pdf`、TeX 源稿与主文件、同步草稿、`spatial_join_v2_kit/` 源码和结果文件、`reference/_text/` 五篇参考论文。\
**评审方式**：只读核查，未修改论文、代码、图表或结果 JSON。对仓库不能证明的事项标注“无法从现有材料确认”。本报告依据当前仓库的正式运行入口重新核查，不沿用旧报告中关于遗留脚本的错误判断。

## 一、盲审总评与打分

论文研究缺少统一键的非结构化对象连接中，如何兼顾候选覆盖、连接质量与昂贵复核工作量。方法由残差空间校准、Top-k 候选生成、GBDT 与自然分布 Platt 概率校准、双阈值路由和 Pair-UDF 复核构成。实验覆盖 DBLP–ACM、PAWS 的文本与 DeepSeek 复核，以及 Oxford–IIIT Pet 的 CLIP 候选实验和 Mock Oracle 上界分析。论文承认文本候选召回已接近饱和、PAWS 的成本与质量存在权衡、Pet 没有真实 VLM 端到端结果。正式文本盲测入口的代码顺序支持“先产出并哈希预测、后读测试标签”的描述，旧报告引用遗留 `run_e2e_v2.py` 得出的正式盲测泄漏指控不成立。**但 DBLP–ACM 是 pair-level 随机划分，跨分区复用了大量左右对象，限制了对象级泛化解释；最终 PDF 封面存在标题裁切和占位字段，当前版本不具备提交条件。**

| 评分项 | 得分 |
|---|---:|
| 选题意义 | 12/15 |
| 创新性 | 9/20 |
| 方法严谨性 | 17/25 |
| 实验充分性 | 17/25 |
| 写作与规范性 | 6/15 |
| **总分** | **61/100** |

**建议：重大修改后再审。**主要理由是创新归因偏弱、DBLP–ACM 划分的对象重叠限制外部有效性，以及最终 PDF 封面存在肉眼可见的严重版式问题。

### 高危问题

1. **最终封面标题超出版心并被裁切。**PDF 第 1 页中文和英文题目右侧均被截断；第 2 页仍出现“学生姓名”“指导教师”“合作导师”“学院名称”等占位符。主文件设置 `BlindReview=false`。证据见 PDF 第 1–2 页、`_thesis_review_bundle_stage/zjuthesis/thesis_original.tex:3–20`、`THESIS_ACCEPTANCE_REPORT.md`“仍需作者手动填写”。
2. **DBLP–ACM 划分没有隔离左右对象。**`split_members.json` 中 train/test 左对象交集 992 个、右对象交集 978 个，val/test 左右交集分别为 754 和 752 个。测试标签读取顺序没有发现泄漏证据，但相同对象出现在训练/校准和测试 pair 中，结果不支持强对象级泛化主张。证据见 `spatial_join_v2_kit/data/dblp_acm_join/split_members.json`；划分策略见 `experiments/prepare_dblp_acm_data.py:30,93–135`。
3. **算法创新的独立性证据不足。**现有方法主要是残差校准、动态困难负例、Anchor MSE、Platt 与双阈值组件的组合。五种子 R@10 中 w/o Anchor 略高于 Full，且均值差远小于种子波动；论文没有分开识别残差结构、困难负例和早停的独立贡献。证据见 `content_original.tex:1086–1090,1178,1228` 与 `results_v2/pet_ablation_5seeds/ablation_summary.json`。
4. **B3 相等阈值处的伪代码与源码有边界歧义。**B3 设置 `tau_l=tau_h=0.5`。源码依次赋值，`p=0.5` 最终会落入 accept；伪代码的 `if p<=tau_l ... else if p>=tau_h` 则落入 reject。是否存在实际概率恰好为 0.5 的样本，现有预测 JSON 未保存该概率，无法确认。证据见 `routing_v2.py:122–126`、`content_original.tex:472–475,666`。

## 二、创新性与工作量横向对标

本论文按验收报告统计为正文 29,665 个中文字符、PDF 83 页、18 图、18 表、3 个算法框和 64 条参考文献，来源为 `THESIS_ACCEPTANCE_REPORT.md`“字数和结构统计”与“复核修订与编译验收”。五篇参考材料只有 TXT 抽取文本，没有对应 PDF，因此页数、准确图表数与版面质量无法从现有材料确认。下面中文字数由仓库 TXT 抽取文件直接统计，受抽取质量影响，不宜作为严格正文排名。

| 参考论文 | TXT 中文字符数 | 图/表/算法编号提及次数* |
|---|---:|---:|
| 侯文武《基于多尺度特征与多模态的时序动作检测算法研究》 | 30,662 | 80 / 50 / 9 |
| 段秋阳《基于自监督对比学习的自动模型评估研究》 | 35,481 | 82 / 28 / 2 |
| 田玺《基于预训练模型的领域知识图谱萃取技术与问答应用》 | 30,262 | 50 / 20 / 2 |
| 段佳芮《深度模型归因解释的评估优化研究》 | 40,302 | 113 / 47 / 7 |
| 桂鸿浩《面向信息抽取的大型语言模型指令数据构建方法研究》 | 46,125 | 68 / 63 / 4 |

以上数据来自 `reference/_text/` 中对应 TXT。*提及次数不是实际图表数量。

论文实现、数据划分、真实 API 调用账本、五种子消融和跨模态候选实验显示了一定工程工作量。但去掉成熟组件和协议工程后，剩下的是轻量残差表示适配、困难负例与 Anchor MSE 的组合设计。文本实验空间增益近饱和，Anchor 消融不支持召回收益，也没有新理论性质或组件级因果消融。因此现有证据适合支持系统实现与经验评估型贡献，不足以支撑强算法首创或普遍性能提升主张。

## 三、方法与公式严谨性审查

- **残差网络**：`content_original.tex:350–352` 与 `spatial_join_v2_kit/spatial_join_v2/calibrator_v2.py:20–39` 一致，均为输入恒等路径加残差分支并作 L2 归一化。源码将 `fc2` 权重和偏置零初始化，确保初始映射为原始空间。
- **InfoNCE**：论文 `content_original.tex:356–358` 的一个正例、M 个负例和温度缩放交叉熵，与 `calibrator_v2.py:169–181` 的 logits 拼接及交叉熵一致。
- **动态困难负例**：源码 `calibrator_v2.py:133–155` 每轮重新编码、稳定排序，并排除同一左对象的所有已知正例。论文描述与实现一致。少于 M 个负例时的策略没有在伪代码中说清楚，当前划分是否会触发不足分支需另行验证。
- **Anchor/Identity MSE**：当前公式 `content_original.tex:360–362` 已将 `lambda_reg` 乘在完整 MSE 上，与源码 `loss = cross_entropy + lambda_reg * anchor_reg` 一致。旧报告中的公式不匹配指控已不适用于当前版本。
- **Platt 校准与 ECE**：`routing_v2.py:46–76` 使用 `train_cal` 拟合 Platt 概率；ECE 及阈值选择使用 `val_select`。该 ECE 属于验证集诊断，不是独立测试估计。
- **双阈值风险路由**：`routing_v2.py:96–126` 与算法 4.2 的网格、扫描方向、风险分母和 `<=`/`>=` 边界大体一致。阈值来自有限验证网格，不构成总体风险保证。

| 算法框 | 核查结果 |
|---|---|
| 算法 4.1，`content_original.tex:367–388` | 训练循环、负例重挖、batch 更新和早停总体对应 `calibrator_v2.py:64–210`。PAWS 旧配置差异已在 `content_original.tex:364,653` 披露。 |
| 算法 4.2，`content_original.tex:454–478` | 阈值扫描与主要不等式匹配 `routing_v2.py:96–126`。B3 相等阈值例外见本节开头。 |
| 算法 4.3，`content_original.tex:518–533` | 正式文本盲测的预测、哈希、后读标签顺序与 `run_multimodal_v2.py:304–372` 相符。 |

## 四、实验设计、公平性与结论边界

### 防泄漏与划分

正式文本入口 `run_multimodal_v2.py` 以空标签集合构造测试候选，完成五变体请求、预测文件落盘和哈希后才在第 372 行读取 `test_blind.csv`。因此当前正式入口不支持旧报告中“盲测前读标签”的指控。Pet 的 `confirm_pet_blind.py:230–253,311–321` 也先写预测及哈希，再读取测试标签。哈希和 JSON 字段本身不能证明历史运行过程，但脚本执行顺序与论文说明一致。

DBLP–ACM 是 pair-level 随机拆分，成员对象跨分区复用；PAWS 和 Pet 的 `split_members.json` 中左右对象分区交集为 0。论文应把 DBLP 结论限定为当前 pair split 条件下的结果。

### 指标口径与基线

- `ReviewRate = review_count / candidate_count`，DBLP Ours 为 957/6355=0.1506，PAWS Ours 为 3292/7500=0.4389。定义见 `content_original.tex:691`。
- `Token Savings` 以 B0 输入加输出 Token 为分母，不等于账单金额。定义见 `content_original.tex:691`，摘要 PDF 第 I 页也有说明。
- PAWS Bootstrap `n_pairs=10954` 比 union/API JSONL 10953 多 1 个未进入 Top-5 union 的测试正例键，正文说明该键不产生请求，见 `content_original.tex:793,814`。
- Bootstrap 为 pair-level、2000 次、seed 42，见 `analysis_outputs/ch5_analysis.json`。它不能代表跨随机划分或共享对象依赖下的泛化区间。
- Pet 五种子 w/o Anchor R@10 为 `0.6393 ± 0.0107`，Full 为 `0.6386 ± 0.0122`。论文未宣称 Anchor 提升召回，但“防漂移稳定”仍没有独立漂移指标，见 `content_original.tex:1086–1090,1178,1228`。
- Pet 摘要、正文和图题明确标记未调用真实 VLM，Mock Oracle 是理想上界，见摘要 PDF 第 I 页及 `content_original.tex:909,954,1011,1110,1234`。
- PAWS Ours 比 B1 多 118 次 review，Token Savings 低于 B1，F1 区间跨 0。论文结论边界基本守住，不能宣称整体优于 B1。证据见 `content_original.tex:844,899,1230,1236` 与 `analysis_outputs/ch5_analysis.json`。

## 五、全量数字与交叉一致性审计

| 指标/数据 | 摘要或正文定位 | 图表位置 | 代码/JSON 真值 | 是否一致 | 问题与风险 |
|---|---|---|---|---|---|
| 论文规模 | 验收报告“字数和结构统计” | PDF 图表目录 IV–VI | 29,665 中文字符、83 页、18 图、18 表、3 算法、64 文献 | 一致 | 页数含封面和前置页。 |
| DBLP 分片 | `content_original.tex:629–650` | 表 5.1，PDF 第 49 页 | fit 5934/1066，cal 1483/266，val/test 各 2473/444 | 一致 | pair split 对象有重叠。 |
| PAWS 分片 | 同上 | 表 5.1 | val 682/682、15000 候选；test 664/664、7500 候选 | 一致 | val top-k=10，test top-k=5。 |
| Pet 分片 | 同上 | 表 5.1 | fit 1480，cal/val/test 各 1332；val/test 各 2220 候选 | 一致 | 正例对数与图片实例数需区分。 |
| DBLP B0/Ours | `content_original.tex:748,766` | 表 5.2、图 5.4 | B0 TP/FP/FN=444/595/0，F1=.5988；Ours=436/513/8，F1=.6260、P=.4594、R=.9820 | 一致 | Ours Recall 下降，收益为质量/复核折中。 |
| DBLP 路由数 | 摘要 PDF 第 I 页，`content_original.tex:748` | 表 5.2 | Ours reject 5398、review 957、accept 0 | 一致 | 957 是单策略 review。 |
| DBLP ECE/R@K | 摘要 PDF 第 I 页，`content_original.tex:748` | 图 5.1–5.2 | ECE .02722→.01170，Raw Top-3 Recall=1.0000 | 一致 | ECE 为 val_select 诊断。 |
| DBLP Token/延迟 | `content_original.tex:819` | 图 5.5 | union n=6355；input Token 均值/中位/P95/max=136.11/133/177/327；延迟 ms=352.08/338.94/504.45/1240.96 | 一致 | 是五变体 union 账本。 |
| PAWS Ours | 摘要 PDF 第 I 页，`content_original.tex:844,852–866` | 表 5.3、图 5.6–5.8 | TP/FP/FN=639/1539/25，F1=.4497、P=.2934、R=.9623，review=3292 | 一致 | 对 B1 的 F1 优势不显著。 |
| PAWS ECE/R@5 | 摘要 PDF 第 I 页，`content_original.tex:844` | 图 5.6–5.7 | Top-5 Recall=.9985，ECE .05295→.04318 | 一致 | 文本检索近饱和。 |
| PAWS Token/延迟 | `content_original.tex:871,899` | 图 5.5、5.8 | union n=10953，input/output=1213051/30961；延迟均值/中位/P95/max=391.91/372.27/615.22/1846.88 ms | 一致 | 请求数大于单变体候选数。 |
| PAWS Bootstrap | `content_original.tex:793–814,1236` | Bootstrap 表，PDF 第 56 页 | Ours-B0 F1 delta −.000527，CI [−.002847,.001292]；Ours-B1 delta .0000045，CI [−.004413,.004428] | 一致 | 区间跨 0，不能声称显著 F1 增益。 |
| PAWS 10954/10953 | `content_original.tex:793,814` | Bootstrap 表注 | bootstrap 10954，union/API 10953 | 一致 | 额外正例键不产生 API 请求，已解释。 |
| Pet R@10/R@20 | 摘要 PDF 第 I 页，`content_original.tex:1113–1136` | 表 5.7、图 5.16 | Raw/Cal R@10=.4617/.6569，R@20=.6186/.8281 | 一致 | 仅候选层结果。 |
| Pet 风险计数 | `content_original.tex:1131` | 表 5.5、5.7 | alpha=.05/.15 正例拒绝错误率=.0423/.1349，AutoAccept=0 | 一致 | 经验比例不是总体保证。 |
| Pet 五种子 | 摘要 PDF 第 I 页，`content_original.tex:1086–1090` | 表 5.6、图 5.15 | w/o Anchor .6393±.0107，Full .6386±.0122 | 一致 | 不支持 Anchor 独立召回增益。 |
| 案例 ID/文本 | `content_original.tex:1157–1170,1200` | 表 5-case，PDF 第 68–71 页 | CSV 四行对应 `(472,226)`、`(726,649)`、`(2,1145)`、PAWS `test_blind_L_112/test_blind_R_112` | 一致 | 文本截断，不能代表总体。 |
| 训练配置 | `content_original.tex:364,653` | 表 5.1 注 | DBLP hidden_dim=64、epochs=5、best_epoch=0；PAWS hidden_dim=256、temperature=.07、epochs=30 | 一致 | PAWS monitor/dynamic 字段缺失，文稿未推断。 |
| 封面与版式 | 主文件 `thesis_original.tex:3–20` | PDF 第 1–2 页 | 占位字段、`BlindReview=false`；日志最大 Overfull hbox 249.73376 pt | **不合格** | 标题实际被裁切，需先修复。 |

## 六、图表、排版、引用与写作硬伤

- PDF 第 1 页的中英文标题横向裁切，第 2 页存在身份占位字段。日志 `thesis_original.log:1642,1647` 报告 134.07495 pt 与 249.73376 pt Overfull hbox，英文标题页 `:1659` 有 106.74445 pt。已通过渲染 PDF 前两页确认。
- 日志还报告 Overfull vbox 最大 228.96573 pt，见 `thesis_original.log:1963,1989`；案例表超宽 2.2433 pt，见 `:2009` 与 `content_original.tex:1156–1166`。验收报告记录编译成功，但成功编译不等于版面合格。
- 18 张图、18 张表、3 个算法的编号和题注可由 `content_original.tex:233–1216`、PDF 图表目录与正文引用核对。全部图的坐标轴、图例、字体和每页表格视觉质量是否均合格，无法从现有核查确认，须逐页人工检查。
- 最终参考文献列表位于 `body/graduate/post/references_original.tex`，共 64 条。主文件输入该文件，`body/ref.bib` 并非最终 PDF 使用的参考文献源。逐条外部核验真实性、引用语境及出版信息，无法从现有材料确认；重点核实 2025–2026 年条目及预印本状态。
- 第二章 2.5–2.10 连续讨论比较维度、统一框架、目标区别、指标、研究空缺和矩阵规则，见 `content_original.tex:174–204` 及 PDF 目录第 III 页，重复感明显。
- 第五、六章重复交代 Anchor 无召回增益、PAWS 负收益、Pet 无真实 VLM、Token 不等于金额，见 `content_original.tex:1170–1195,1228–1238`。透明披露需要保留，但多次复述挤占分析篇幅。
- “Anchor 主要用于防漂移稳定”属于设计解释，缺少独立漂移指标，见 `content_original.tex:1086–1090,1228`。

## 七、模拟答辩委员会连环追问

| 问题 | 评委考察点 | 现有材料下稳妥回答边界与证据 |
|---|---|---|
| 1. 去掉成熟组件后，独立算法贡献是什么？ | 创新是否被工程包装放大 | 只能主张残差校准、困难负例与 Anchor 的组合设计及指定数据上的经验结果，不能主张新理论或普遍优越性。`content_original.tex:348–390,1213` |
| 2. DBLP 左右对象跨分区重叠，为何结果可解释为泛化？ | 划分有效性 | 应承认 pair-level 随机划分，不声称未见对象泛化。`data/dblp_acm_join/split_members.json`、`prepare_dblp_acm_data.py:30,93–135` |
| 3. 正式入口是否在盲测前读测试标签？ | 协议真实性 | 当前代码显示空标签构候选，推理和哈希后读标签；遗留 `run_e2e_v2.py` 不是论文正式入口。`run_multimodal_v2.py:224–226,304–372` |
| 4. Anchor 防漂移的直接测量是什么？ | 归因与证据边界 | 当前只有候选召回消融，无独立漂移量化；Full R@10 也不高于 w/o Anchor。`content_original.tex:1086–1090,1228` |
| 5. PAWS 多 118 次 review 且 Token Savings 低于 B1，部署价值是什么？ | 负收益是否回避 | 只能按应用召回偏好讨论；Recall 区间为正但 F1 区间跨零，不能称全面优于 B1。`analysis_outputs/ch5_analysis.json`、`content_original.tex:1230,1236` |
| 6. Pet 哪些数字来自真实 VLM？ | Mock Oracle 边界 | 没有真实 VLM 调用；R@K 是候选指标，F1 是理想 Mock Oracle 上界。摘要 PDF 第 I 页、`summary_pet_test_blind.json`、`content_original.tex:1110` |
| 7. Token Savings 为什么不能换算费用？ | 成本定义 | 没有价格表、生产重试或完整账单信息。`content_original.tex:691,871,899` |
| 8. PAWS Bootstrap 10954 比 union JSONL 多 1 是什么？ | 统计总体 | 一个测试正例未进 Top-5 union 候选，但纳入 pair 重采样，不产生请求。`content_original.tex:793,814` |
| 9. DBLP 校准器训练 5 epoch 后 best_epoch=0，训练收益在哪里？ | 训练效果与目标 | audit 显示 epoch 0 Recall@10 已为 1.0，后续未更高；不能用 loss 下降替代候选收益。`results_v2/dblp_acm_test_deepseek/summary_v2.json` 的 `calibrator_audit` |
| 10. B3 概率恰为 0.5 时接受还是拒绝？ | 边界定义 | 代码最终接受，伪代码拒绝优先；实际概率及受影响数量无法从 JSON 确认。`routing_v2.py:122–126`、`content_original.tex:472–475` |
| 11. Bootstrap 能证明跨划分稳定吗？ | 统计显著性范围 | 不能，只是固定 pair 总体的经验区间。`analysis_outputs/ch5_analysis.json`、`content_original.tex:1188,1238` |
| 12. 文本候选召回饱和时，空间校准主要价值是什么？ | 研究问题与结果是否对应 | 文本结果主要支撑概率分流与工作量折中，显著候选提升出现在 Pet 候选层。`content_original.tex:748,844,1234` |

## 八、按严重程度排序的返修清单

### P0（送审前必须修）

1. **修复封面和提交字段。**位置：PDF 第 1–2 页、`thesis_original.tex:3–20`。问题：标题被裁切、身份字段占位、盲审开关未处理。验证标准：按实际提交与匿名要求填字段并重编译，逐页渲染后标题完整在版心内，PDF 不再出现模板占位文字。
2. **处理 DBLP–ACM 对象重叠。**位置：`prepare_dblp_acm_data.py:30,93–135`、`split_members.json`、`content_original.tex:629–650,1188`。问题：pair split 重用了大量左右对象。验证标准：增加对象隔离评测并报告 R@K、F1、成本；若本轮无法补实验，则在摘要、结论和有效性声明中明确限定为 pair-level 结果。
3. **统一 B3 相等阈值语义。**位置：`routing_v2.py:122–126`、`content_original.tex:472–475,666`。问题：`p=0.5` 的源码与伪代码决策冲突。验证标准：明确唯一规则，同步代码和算法框，并用边界单元测试验证。

### P1（强烈建议修）

1. **补充组件消融或收窄因果语言。**位置：`content_original.tex:1050–1100,1178,1228`。问题：组件独立收益与“防漂移”没有充分证据。验证标准：固定其余设置逐项消融，报告多种子均值、样本标准差和配对差区间；若不补实验，将防漂移表述限定为设计动机。
2. **压缩第二章重复框架。**位置：`content_original.tex:174–204`。验证标准：合并重复小节，每节保留具体文献对照结论，而非重复复述比较规则。
3. **明确 ECE 的验证集属性。**位置：`content_original.tex:748,844` 与 `routing_v2.py:46–76`。验证标准：图题、表题、正文统一标记为 val_select ECE；如报告测试 ECE，必须说明其仅事后诊断、不用于调参。
4. **逐页核验图表。**位置：PDF 图表目录 IV–VI、`content_original.tex:233–1216`。验证标准：对 18 图、18 表、3 算法逐项记录引用、刻度、单位、图例、可读性与边界，修复所有越出版心项目。
5. **逐条核验 64 篇参考文献。**位置：`body/graduate/post/references_original.tex`。验证标准：与 DOI 或出版方记录核对作者、标题、年份、卷期页码、出处和正文引用语境，重点核查 2025–2026 年文献与预印本。

### P2（排版与说明优化）

1. **减少重复局限说明。**位置：`content_original.tex:1170–1195,1228–1238`。验证标准：结果章节保留一次误差分析，第六章集中总结限制，摘要只留必要边界。
2. **说明困难负例不足时的处理。**位置：`content_original.tex:367–390`、`calibrator_v2.py:133–155`。验证标准：给出最小可用负例数或明确不足时跳过/报错规则，并提供对应测试。
3. **修正案例表和浮动体留白。**位置：`content_original.tex:1156–1166`、日志 `:1989,2009`。验证标准：表格完整处于版心，分页无异常大块留白，相关 Overfull 提示消除。
