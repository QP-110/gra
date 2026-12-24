# 实验结果汇总

> 整理日期：2026-12-22。本文汇总仓库中已保存的实验报告与审计记录，不新增实验，也不重新读取或计算任何测试标签。指标及解释均以链接的原始报告、协议和审计记录为准。

## 证据状态

- **开发结果**：用于开发划分上的方法或参数观察，不等同于独立测试确认。
- **冻结评估**：固定配置执行过一次；测试标签已触及的集合不得重跑、调参、补算或改包装为新确认。
- **受控但有限**：任务构造或测量范围受限，不能支撑广泛泛化、生产成本或端到端结论。
- **审计/中止**：存在协议偏差或报告失败，不作为有效实验结果。
- P/R/F1 分别为 precision、recall、F1。API token 数是用量记录，不是经核验的账单金额。

## 结果总览

| 数据集 / 任务 | 状态与规模 | 结果 | 解释与限制 | 主要证据 |
|---|---|---|---|---|
| WDC Products，官方 `train_large/valid_large` | 开发集；valid 500 个真值对；scorer 与 raw cosine 各 3,360 个配置 | scorer 最佳 F1=0.9827（P=1.000、R=0.966）；raw cosine 最佳 F1≈0.9806。两者最佳点均为 20,000 候选、1,000 次 `cluster_id` oracle callback | 两个开发参考点接近。callback 是逻辑 oracle 计数，不是真实 UDF 成本、时延或费用；valid 已用于选点 | [开发报告](results/wdc-products-official-split-development-v2.json)、[网格 CSV](results/wdc-products-official-split-development-v2-grid.csv) |
| WDC Products，`rnd000un_gs` | 冻结确认；500 真值对；单次计分，成员内容打开两次的偏差已披露 | scorer P/R/F1=0.9694/0.8880/0.9269，5,000 候选；raw cosine=0.9309/0.9160/0.9234，10,000 候选 | scorer precision 较高而 recall 较低，是指标权衡，不是全面优胜。候选+oracle callback 是 proxy | [确认报告](results/wdc-products-confirmatory-known-entity-v1.json)、[协议](data/manifests/wdc-products-confirmatory-protocol-v1.json) |
| WDC 本地确定性对象键缓存 | 开发 workload；5,000 候选对、10,000 对象请求；每种模式 7 次 | 无缓存/缓存实际调用 10,000/1,000；复用率 0.900；预测集合相同。UDF CPU 中位数 0.1270/0.01252 秒；workload 墙钟中位数 0.1421/0.01747 秒 | 仅说明此固定本地 workload 的复用和耗时差异，不代表网络服务或生产成本 | [测量](results/wdc-object-key-cost-development-v1.json)、[协议](data/manifests/wdc-object-key-cost-development-v1/protocol.json) |
| WDC DeepSeek 对象键 UDF | 开发集；1,000 个唯一对象 API 请求，无确认测试 | P/R/F1=1.000/0.122/0.2175；167,937 输入、16,894 输出 token；延迟中位/P95=453.4/759.2 ms；批量墙钟 140.96 秒；0 次重试 | 高 precision 伴随很低 recall。账单未核验，远程时延不是生产 SLA | [结果](results/wdc-deepseek-object-key-development-v1.json)、[协议](data/manifests/wdc-deepseek-object-key-development-v1/protocol.json) |
| FGVC-Aircraft，细粒度类别连接 | 受控测试；官方 train/test；5 个种子；测试真值对 27,761 | scorer+本地类别 UDF 平均 P/R/F1=0.03185/0.01252/0.01798；候选召回均值 0.03225。UDF 中位/P95 均值约 17.14/27.06 μs | 负结果显示候选覆盖差。左右侧按真实类别分层构造，不是标签盲外部验证；计时排除图像解码/特征准备，不能外推生产成本 | [结果](results/aircraft-independent-confirmatory-v1.json) |
| Abt-Buy，给定 pair 分类 | 审计排除；1,916 对，正例 206 | 记录值 P/R/F1=0.8690/0.9660/0.9149；TP/FP/FN/TN=199/30/7/1,680 | 测试标签在 API 请求前载入内存，虽未进入提示或预测逻辑，仍不符合严格标签盲流程；不能当有效封存测试确认或用于迭代 | [结果/偏差](results/abt-buy-deepseek-confirmatory-v1.json)、[协议](data/manifests/abt-buy-deepseek-confirmatory-v1/protocol.json) |
| Walmart–Amazon，给定 blocked pairs | 冻结、先预测后读标签；2,049 对，正例 193 | P/R/F1=0.9020/0.2383/0.3770；TP/FP/FN/TN=46/5/147/1,851。2,049 请求、0 重试；375,696 输入、6,096 输出 token；墙钟 206.38 秒；延迟中位/P95=395.1/583.9 ms | 低召回。只评估给定候选对，不测候选召回/all-pairs 生成；测试不得再用于迭代或错误分析；账单未核验 | [结果](results/walmart-amazon-deepseek-confirmatory-v1.json)、[协议](data/manifests/walmart-amazon-deepseek-confirmatory-v1/protocol.json) |
| DBLP–ACM，DeepSeek pair predicate UDF | 冻结、预测持久化后读标签；2,473 对，正例 444 | DeepSeek P/R/F1=0.9250/1.0000/0.9610；标准化标题基线=0.8679/0.9324/0.8990。2,473 请求、1 次重试；454,570 输入、6,939 输出 token；墙钟 773.51 秒；延迟中位/P95=409.9/634.5 ms | 固定划分描述性比较，不代表统计显著或普遍优势；只测给定 pairs，不测对象键、候选生成或端到端生产成本；测试不得再比较/调参/分析错误 | [结果](results/dblp-acm-deepseek-pair-udf-v1.json)、[协议](data/manifests/dblp-acm-deepseek-pair-udf-v1/protocol.json) |
| Flowers102 / CLINC150 | 审计中止；测试标签已读取；无有效结果 JSON | 不报告性能指标 | Flowers102 汇总时缺 `candidate_recall`；CLINC150 缺 `udf_total_seconds`。不得重跑、补算或作为结果 | [Flowers 审计](results/flowers102-confirmatory-abort-audit-v1.json)、[CLINC 审计](results/clinc150-confirmatory-abort-audit-v1.json) |
| WDC Block Small | 数据接触审计，非结果 | 不报告性能指标 | 读取左右表各两条带 `cluster_id` 的记录，未读 `test.csv`；测试对象标签仍可能暴露，不可用于独立确认或调参 | `handoff.md` 的 2026-12-22 审计记录 |

## WDC 结果细节

### 开发网格

官方划分包含 2,817 个训练 offers、1,000 个验证 offers；两侧各 500 个 cluster，验证转换任务有 500 个真值对。表示为 512 维 signed feature-hashing TF-IDF（词 unigram/bigram、字符 3–5 gram），IDF 只在训练集拟合。scorer 和 raw cosine 各评估 3,360 个配置，共 6,720 个方法配置。

scorer 最高 F1 点为 top-k=40、gap=1.2、阈值 0.0/0.4，P/R/F1=1.000/0.966/0.9827；候选 20,000、review 19,999、oracle callback 1,000。raw cosine 最高 F1 约 0.9806，也为 20,000 候选和 1,000 次 callback。scorer 在 P≥0.95 约束下最高召回点 P/R/F1=0.9545/0.966/0.9602。P=1.000、R=0.904、F1=0.9496 的另一 operating point 使用 5,000 候选、4,999 review、999 次 callback。

`cluster_id` oracle 模拟复核结果，不是真实模型或服务；callback 和候选+callback 等权和不能称为真实成本。验证集参与配置选择，因此这里只是开发结果。

### 冻结确认

scorer F1=0.9269，raw cosine F1=0.9234；scorer precision 更高（0.9694 对 0.9309），recall 更低（0.888 对 0.916）。结论应表述为 precision–recall 权衡。报告披露：确认文件内容打开两次，首次在计算指标前因过严的跨 split 原始 ID 重叠断言中止；第二次用 split-scoped ID 修正后计分一次，没有根据确认标签改参数。

### 对象键与缓存

本地键缓存实验固定 5,000 候选对、10,000 逻辑对象请求，预测集合相同，实际本地函数调用从 10,000 降至 1,000。DeepSeek 对象键实验只请求 1,000 个唯一对象（相对 10,000 个无缓存逻辑请求），复用率 0.900，但 recall 仅 0.122。两项均为 WDC 开发数据结果，不是独立测试确认；token/时延不能换算成未经核账的金额或生产 SLA。

## 跨数据集 pair-UDF

Abt-Buy、Walmart–Amazon 和 DBLP–ACM API 实验均针对基准提供的 pair/blocked-pair 集合，而不是本文完整候选生成流程。Abt-Buy 因标签提前载入有协议偏差，应从有效确认中排除；Walmart–Amazon 是低召回结果；DBLP–ACM 相对标准化标题基线的单次差异只宜描述性报告。三者 token 均未与账户账单核对；批次墙钟和单次延迟不是部署 SLA。

## 未完成或不可声称的事项

- **WDC 真实 UDF 成本**：`cluster_id` oracle 不是实际服务；本地确定性键只验证固定 workload 的缓存计数/CPU 时间，没有真实部署 UDF 的端到端测量。
- **缓存收益生产外推**：0.900 复用率和本机耗时只适用于记录中的键函数、对象与请求模式，不代表生产费用、延迟或整体收益。
- **生产压测/全流程成本**：未覆盖线上网络、队列、存储、并发、失败恢复、账单及部署开销，没有生产 SLA 证据。
- **独立视觉泛化**：Aircraft 当前 test 已触及且构造依赖类别分层；Flowers102/CLINC150 标签已触及但无有效结果。不得回头补算。
- **未触及 WDC 确认测试**：`rnd000un_gs` 已访问，不能再作为独立验证集。
- **ANN 与完整消融**：没有 HNSW/IVF 召回—时延—内存权衡，也没有覆盖全部组件的完整系统消融。

## 汇总结论

现有证据表明：WDC 官方开发集上校准 scorer 与 raw cosine 最佳 F1 接近；一次冻结 WDC 评估中 scorer 提高 precision、降低 recall，未显示全面优势。WDC 开发 workload 证实对象级缓存能减少本地键函数调用，但 DeepSeek 对象键召回偏低。Aircraft 受控实验显示严重候选覆盖不足。不同 pair-UDF 数据集结果差异明显，且受任务、提示和协议边界限制，不能外推为候选生成能力、跨域普遍优势或生产成本。

论文可完整汇报已保存结果与负结果，但不能把缺失证据写成已完成结论。若后续补足，须使用新的未触及数据/测试快照、预先冻结协议，并测量部署形态 UDF 与完整工作流；不能通过复用已访问标签补救。
