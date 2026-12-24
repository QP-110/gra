# 论文最终验收报告

日期：2026-12-24

## 编译验收

在 `_thesis_review_bundle_stage/zjuthesis/` 清理辅助文件后连续运行两遍 `xelatex -interaction=nonstopmode thesis_original.tex`。两遍退出码均为 0，输出 PDF 为 82 页。日志未发现 `LaTeX Error`、`Missing character`、`Undefined reference` 或未定义 citation。

仍有既有 Overfull hbox 提示，主要位于封面和第 4 章特征表，最大约 249.7 pt。本轮没有改动第 1–5 章实验数据。

## 字数和结构统计

- 第 1 章 绪论：3885 个中文字符
- 第 2 章 相关工作与研究现状：4549 个中文字符
- 第 3 章 问题定义与系统总体框架：4042 个中文字符
- 第 4 章 空间校准与分级判定方法：7049 个中文字符
- 第 5 章 系统实现与实验评估：8288 个中文字符
- 第 6 章 总结与展望：1852 个中文字符
- 正文总计：29665 个中文字符
- 图标签：18 个
- 表标签：18 个
- 算法环境：3 个
- 参考文献：64 条

## 本轮完成事项

- 第 6 章扩写至约 1,852 个中文字符，新增三条工作主线、RQ1–RQ5 结论汇总表 `tbl:6-1`、定量限制和四条可执行的未来工作方向。
- Bootstrap 说明补充 PAWS `n_pairs=10954` 的构成，明确比 10,953 条 union JSONL 多出的 1 个 test_blind 正例键。
- 案例表逐一解释 `(472,226)`、`(726,649)`、`(2,1145)` 和 `(test_blind_L_112,test_blind_R_112)`。
- TeX 与 Markdown 已同步更新。

## 初次验收记录中的待办（后续状态见复核修订）

- 封面字段 `StudentName`、`StudentID`、`AdvisorName`、`Department`、`ColaboratorName` 当前仍为模板占位符。
- 本地未记录实际 CPU/GPU 型号、驱动版本和完整系统库版本，验收报告不推测硬件信息。
- `_thesis_review_bundle_stage/zjuthesis/out/` 为编译日志目录，未纳入提交。

## 2026-12-24 复核修订与编译验收

- 修正第 4.1 节 Anchor/Identity MSE 正则公式，使 `lambda_reg` 作用于完整归一化 MSE；公式采用多行 `array` 排版。摘要、正文和 `thesis_draft.md` 已同步更新。
- 明确披露 PAWS 冻结 DeepSeek 主结果使用早期配置 `hidden_dim=256`、`temperature=0.07`、`epochs=30`，因真实 API 预算限制保留冻结结果。其 JSON 未记录 monitor 和 `dynamic_negatives` 字段，文稿不据字段缺失推断开关状态。DBLP–ACM 与 Pet 正式入口采用当前默认配置，相关证据为 DBLP 结果审计字段、Pet 冻结确认脚本调用参数及 `calibrator_v2.py` 默认值。
- 正文明确 `run_multimodal_v2.py` 是论文文本盲测入口，`confirm_pet_blind.py` 是 Pet 冻结确认入口；遗留 `run_e2e_v2.py` 的文件说明已标注为早期调试入口，执行逻辑未改。核对 `run_multimodal_v2.py` 后确认其在 test 评测候选构造时传入空标签集合，并在五变体预测及 SHA-256 汇总后读取 `test_blind.csv`；校准器调用传入 `train_cal` monitor。
- 摘要区分 Ours 单策略 957 条 review 与五变体 API union 账本 6,355 条记录，并注明 Token Savings 不等同账单金额；Pet 数值前置标明为离线候选召回/Mock Oracle 理想上界且未调用真实 VLM。全文已统一将“保形正则”替换为“恒等锚定正则（Anchor/Identity MSE 正则）”。
- 第 4 章特征表列宽、左对齐和长字段换行已调整；`tbl:6-1` 第三列使用 `\raggedright`；PAWS Bootstrap 表注说明 `n_pairs=10954` 中额外正例键不产生 API 请求。
- 未调用 DeepSeek API，未修改 `results_v2/` 中任何 JSON，也未改动校准器训练或路由核心逻辑。`run_e2e_v2.py` 仅修改文件 docstring。
- 清理 `zjuthesis` 根目录的 TeX 辅助文件后连续执行两遍 `xelatex -interaction=nonstopmode thesis_original.tex`，退出码分别为 0 和 0。最终 PDF 为 83 页。最终 `thesis_original.log` 未检出 `LaTeX Error`、`Missing character`、未定义引用或未定义 citation。
- 仍有 Overfull 提示。最大 Overfull hbox 为 `249.73376 pt`，位于封面；另有封面 `134.07495 pt`、英文标题页 `106.74445 pt`、案例表 `2.2433 pt`。原第 4 章特征表的 Overfull hbox 已消除。剩余 Overfull vbox 最大 `228.96573 pt`，需结合分页与表格浮动行为继续人工检查。

### 核验备注

此前盲审报告第 1、3 项把遗留入口 `run_e2e_v2.py` 当作论文正式文本盲测入口，关于正式盲测时序及 DBLP 当前入口 monitor 的判断有误。复核确认正式文本入口是 `run_multimodal_v2.py`，该脚本先以空标签集推理、完成五变体预测与 SHA-256 后再读取测试标签，并向训练校准器传入 `train_cal` monitor。PAWS 早期配置差异属真实情况，现已在正文、摘要表述上下文和同步草稿中披露。

## 仍需作者手动填写

- 封面字段 `StudentName`、`StudentID`、`AdvisorName`、`Department`、`ColaboratorName` 仍是占位符，`BlindReview` 当前为 `false`，须按最终提交要求处理。
- 本地未记录实际 CPU/GPU 型号、驱动版本和完整系统库版本，验收报告不推测硬件信息。
- `_thesis_review_bundle_stage/zjuthesis/out/` 为未跟踪编译日志目录，未纳入提交。
