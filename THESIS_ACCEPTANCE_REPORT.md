# 论文验收报告

日期：2026-12-24

## 结论

验收未通过。两遍 XeLaTeX 都写出了 PDF，但都以错误状态退出，当前 PDF 不应作为正式通过的构建结果。

## 检查结果

- 编译：两遍分别输出 68 页和 70 页。第二遍仍有 `Missing \\endcsname inserted`，定位于含 `test\\_blind` 的小节标题辅助文件写入；摘要 `abstract_original.tex` 第 13–14 行的 `train_cal` 触发 `Missing $ inserted`。第一遍报告未定义引用，第二遍没有该警告。
- 字体：日志未发现 `Missing character`。
- 排版：存在多处 Overfull hbox，最大约 249.7 pt，表格也有超宽报告。目录、3.1 公式、3.5、4.1/4.3、第 5 章主要图表和参考文献首页已渲染抽检。
- RQ：第 1.3、2.9 与 6.1 节的 RQ1–RQ5主题一致，但三处问句与回答措辞不同，未证明逐字一致。
- PDF 文本残留：未检出 `###` 和 `signed TF-IDF`，未发现空白算法目录页。仍有封面占位符“学生姓名”和旧词 `cluster_id oracle`。
- 数字：中英文摘要中的核心 F1、调用量、ReviewRate、Token Savings、ECE、Top-k Recall 与第 5–6 章对应数值匹配。该项为文本匹配抽查。
- 引用：参考文献编号 `[1]–[64]` 连续，但正文没有引用 `[29]`、`[32]`、`[33]`、`[42]`、`[43]`。正文引用目标均存在，部分图表标签没有正文显式引用。

## 待补充与处理

1. 填入封面 `StudentName`、`StudentID`、`AdvisorName`、`Department`、`ColaboratorName`。
2. 补充表 5.1 六个训练分片候选对数，位于 `content_original.tex` 第 517、518、521、522、525、526 行。
3. 修复摘要 `train_cal` 排版和含下划线小节标题的辅助文件错误，再连续编译两遍。
4. 处理五条未被正文引用的文献并复查表格超宽。
5. 结合语境确认是否保留 `cluster_id oracle` 旧词。

日志、文本审计和渲染页面保存在 `zjuthesis/out/` 本地验收目录中，此目录不纳入本次提交。
