# 论文验收报告

日期：2026-12-24

## 本轮结论

指定的四处编译与排版修复已完成。清理旧 `.aux`、`.toc`、`.lot`、`.lof` 后连续运行两遍 XeLaTeX，两遍退出码均为 0。第二遍未发现 `Missing $ inserted`、`Missing \endcsname inserted`、未定义引用、缺失字符或 LaTeX Error。生成 PDF 共 70 页。

## 修复与验证

- 英文摘要中的 `train_cal` 已改为 `train\_cal`，摘要下划线编译错误消失。
- Pet test_blind 小节改用 `sec:pet-test-blind` 标签，全文没有旧标签或引用残留。
- 表 5.2 和表 5.3 已用 `\scriptsize` 与 `\tabcolsep=2.5pt` 收窄，并简写表头。第二遍日志不再报告这两张表的超宽。
- 第 2 章补回 `[29]`、`[42]`、`[43]` 对 PR/ROC 评价关系的引用，以及 `[32]`、`[33]` 对排序和概率估计关系的引用，并同步到 `thesis_draft.md`。
- 参考文献 `[1]–[64]` 编号连续，且全部至少被正文引用一次。

## 仍存在的问题

第二遍仍报告其他位置的 Overfull hbox，包括封面 249.7 pt 和 134.1 pt、英文封面 106.7 pt、公式附近 98.2 pt，以及表 5.1 附近 17.4 pt。这些不属于本轮指定的两张 13 列表格，本轮未扩展修改。

待人工补充项仍包括封面 `StudentName`、`StudentID`、`AdvisorName`、`Department`、`ColaboratorName`，以及表 5.1 的六个训练分片候选对数 TODO，位于 `content_original.tex` 第 517、518、521、522、525、526 行。PDF 中还保留此前报告的 `cluster_id oracle` 旧词。

编译日志和生成文件在 `_thesis_review_bundle_stage/zjuthesis/out/`。
