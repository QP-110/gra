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


## 2026-12-24 第 1 轮自动闭环修复与编译复核

- 封面主文件使用模板提供的 `\titletwolines` 与 `\titleengtwolines`，标题分别拆成两行；姓名、学号、导师、学院及合作导师仍保留占位符，未填写虚构信息。
- 根据三个 `split_members.json` 复算 DBLP–ACM 对象交集并在摘要、表 5.1 注、5.2 节和 6.2 节披露；PAWS 与 Pet 的对应左右对象交集为 0/0。DBLP 结论已限定为 pair-level 随机划分结果，不构成未见对象级泛化证明。
- 算法 4.2 伪代码和 B3 说明已统一为先检查 `p >= tau_h` 再检查 `p <= tau_l`。历史 JSON 未保存精确概率，无法回溯是否出现 `p == 0.5`。新增 `spatial_join_v2_kit/tests/test_routing_boundary.py`，`python -m unittest discover -s spatial_join_v2_kit\tests -v` 通过 1 项测试。未修改 `routing_v2.py` 或 `calibrator_v2.py`。
- Anchor 表述已限定为设计动机，并明确当前实验未单独测量漂移、五种子结果不支持额外 R@10 召回收益。DBLP–ACM 与 PAWS ECE 标注为 `val_select`，Pet 确认 ECE 标注为 `test_blind`。第 2 章原 2.5–2.10 内容合并精简为三个小节，第 5 章重复局限说明已收拢。
- 算法 4.1 补充负例不足边界：动态模式跳过零负例组，1 到 M-1 个负例与固定形状重排不兼容；没有改动核心训练逻辑。案例表已调整窄列和左对齐，之前 2.2433 pt 的 overfull hbox 已消失。
- 在 `zjuthesis/` 根目录删除已知 TeX 辅助文件后连续运行两次 `xelatex -interaction=nonstopmode thesis_original.tex`，两次均退出码 0。最终 PDF 为 81 页。日志未发现 `LaTeX Error`、`Missing character`、未定义引用或 citation。
- 最新日志剩余 Overfull hbox 为 8.33191 pt 和 28.1795 pt，均出现在封面标题行（日志第 1642、1647 行）；渲染检查确认中英文题目均分两行且完整位于下划线槽位内。剩余 Overfull vbox 为 228.96573 pt（日志第 1982 行，输出 PDF 第 52 页附近的 Pet 图表浮动页）。案例表的 2.2433 pt overfull 已消除。PDF 第 1–3 页已渲染检查，另核验英文题目页。
- 未调用外部 API，未修改 `results_v2/` 结果文件，未将 `_thesis_review_bundle_stage/zjuthesis/out/` 纳入版本控制。

## 2026-12-24 Pet 图表分页复核

- 将 Pet test_blind 候选召回图与可靠性曲线改为分页浮动，并将宽度调整为版心宽度的 72%。重新连续运行两遍 `xelatex -interaction=nonstopmode thesis_original.tex`，退出码均为 0，PDF 为 81 页。
- 渲染复核 PDF 第 52–53 页，Pet 候选召回图、可靠性曲线及图题完整显示，无页底裁切；此前日志中 228.96573 pt 的 Overfull vbox 已消失。
- 最新日志仅剩两条封面标题 Overfull hbox，分别为 8.33191 pt、28.1795 pt（日志第 1642、1647 行）。本次编译未发现 `LaTeX Error`、`Missing character`、未定义引用或 citation。封面标题视觉上完整处于模板下划线槽位中。
- `python -m unittest discover -s spatial_join_v2_kit\tests -v` 通过 1 项 B3 相等阈值边界测试。未修改 `routing_v2.py`、`calibrator_v2.py` 或 `results_v2/`；编译目录 `zjuthesis/out/` 未跟踪、未纳入版本控制。

## 2026-12-24 精准修复与引用闭环（本轮）

- 修复 `tbl:6-1` 的证据定位列，全部改为动态 `表~\\ref{...}`、`图~\\ref{...}`，避免第 5 章三张设置表造成硬编码表号错位。
- 统一 DBLP--ACM 延迟 P95 为 `504.45 ms`，首次账本说明注明 P95 按 `numpy.quantile(...,0.95)` 计算。同步更新 `thesis_draft.md`。
- 在 `tbl:5-setup-1` 表注及第 6.2 节补充 `split_members.json` 复算的对象交集。DBLP--ACM 为 train_fit∩test_blind 左右 `992/978`、train_cal∩test_blind `591/593`、val_select∩test_blind `754/752`，PAWS 与 Pet 三组均为 `0/0`，结论限定为 pair-level 划分。
- 在算法 4.1 说明和研究限制中披露 `run_multimodal_v2.py:206--214`、`confirm_pet_blind.py:100--108` 将全量 `raw_a/raw_b` 无标签向量传入校准器，困难负例池属于 transductive 无标签对象池，严格不读取 test_blind 标签但不是严格 inductive，现有材料没有 inductive 对照结果。
- 按 `calibrator_v2.py:57--58,165,169` 补充困难负例少于 `M` 时的跳过与固定形状张量约束，并注明尚未单独统计历史运行是否触发相关分支。
- 为此前未用的 21 个 `fig:/tbl:` 标签补正文动态引用。Python 扫描 `content_original.tex` 的全部 39 个 `fig:/tbl:/alg:` 标签，未被 `\\ref`、`\\eqref` 或 `\\hyperref` 引用的标签数为 `0`。
- 在 `_thesis_review_bundle_stage/zjuthesis/` 连续运行两遍 `xelatex -interaction=nonstopmode thesis_original.tex`，退出码分别为 `0` 和 `0`。最终 `thesis_original.log` 未检出 `LaTeX Error`、`Missing character`、`Undefined reference` 或未定义 citation。
- 对 `_thesis_review_bundle_stage/` 文本文件扫描 `504.43`，命中数为 `0`。本轮未调用外部 API，未修改 `spatial_join_v2_kit/results_v2/` 中任何既有结果 JSON，未改动 `calibrator_v2.py`、`routing_v2.py` 核心逻辑，封面个人信息占位符保持不变。编译辅助目录未纳入版本控制。


## 2026-12-25 封面信息更新

- 已填写申请人姓名：李振涛。
- 已填写学号：22451323，并同步显示于中文封面顶部学号栏。
- 已填写指导教师：杨智慧。
- 已填写所在学院：软件学院。
- 专业保持为人工智能，研究方向保持为非结构化数据连接，年级参数保持为 2026。
- 合作导师、中国图书分类号、密级与保密期限、论文递交日期均按作者要求留空。
- `BlindReview=false` 保持不变，表示当前生成普通提交版封面并显示已填写的个人信息。
- 连续运行两遍 `xelatex -interaction=nonstopmode thesis_original.tex`，退出码均为 0。未发现 `LaTeX Error`、`Missing character`、未定义引用或未定义 citation。

## 2026-12-25 年级参数更新

- 将 `thesis_original.tex:7` 的 `Grade` 从 `2026` 更新为 `2024`。
- 连续运行两遍 `xelatex -interaction=nonstopmode thesis_original.tex`，退出码均为 `0`，未发现 LaTeX 错误、缺失字符、未定义引用或未定义 citation。

## 2026-12-25 零 API 成本补充对照实验

- 新建 `spatial_join_v2_kit/experiments/run_pet_inductive_and_drift.py`，仅使用冻结 CLIP 缓存和现有 `calibrator_v2.py` 函数，未修改校准器默认行为。实验在 Pet `val_select` 上使用种子 `[11, 29, 47, 83, 101]`，比较 transductive 与严格 inductive 困难负例池以及 `lambda_reg=0.5/0.0`，记录 R@1/3/5/10/20 和 `1-cos(raw, calibrated)` 的平均、最大位移及配对差值。
- Pet 新结果写入 `spatial_join_v2_kit/results_v2/pet_inductive_drift_5seeds/summary.json`。transductive `lambda_reg=0.5` 的 R@10 为 `0.6386±0.0121`，transductive `lambda_reg=0.0` 为 `0.6393±0.0107`；inductive 两组分别为 `0.7183±0.0200` 和 `0.7197±0.0149`。相同正则权重下 inductive 相对 transductive 的 R@10 配对差值均值分别为 `+0.0797` 和 `+0.0803`。这些数字仅属于补充对照，不替换第 5 章主结果。
- 新建 `spatial_join_v2_kit/experiments/run_dblp_disjoint_offline.py`，仅使用 DBLP--ACM 原始 `train_fit`、`train_cal`、`val_select` 非盲分片重构正例连通分量，生成 `spatial_join_v2_kit/data/dblp_acm_entity_disjoint/`。六组左右对象交集检查均为 `0/0`，跨新分片排除 5523 条 pair，原始 `test_blind.csv` 未读取。
- DBLP 对象隔离诊断使用 `--udf mock`，仅在新 `val_select` 上运行，结果写入 `spatial_join_v2_kit/results_v2/dblp_acm_entity_disjoint_offline/summary.json`。Raw/Calibrated R@1/3/5/10/20 均为 `1.0000`，val_select ECE 为 `0.00799/0.00367`，Mock 路由 TP/FP/FN/F1 为 `262/8/4/0.9776`，外部 API 调用数为 `0`。Mock 结果不作为真实 DeepSeek 或 VLM 证据。
- 第 5.8 节新增独立补充小节，并同步写入 `thesis_draft.md`。原第 5.2--5.7 节主表和主结果数字未改写或混用。
- 连续运行两遍 `xelatex -interaction=nonstopmode thesis_original.tex`，退出码均为 `0`。第二遍日志未发现 `LaTeX Error`、`Missing character`、`Undefined reference` 或未定义 citation。未调用外部 API，未修改 `results_v2/` 下任何既有结果目录，未改动 `calibrator_v2.py`、`routing_v2.py`。
