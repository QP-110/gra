# Thesis review bundle

- `zjuthesis/thesis_original.pdf`: compiled thesis for review.
- `thesis_draft.md`: editable thesis manuscript.
- `thesis_body_source.md`: manuscript body source.
- `zjuthesis/`: LaTeX source, thesis template files, bibliography, and all figures used by the thesis.

To rebuild the PDF, install the TeX packages/fonts required by the Zhejiang University thesis template, open a terminal in `zjuthesis/`, and run `xelatex thesis_original.tex` (run it again to resolve references if needed). The bundled generated source is `body/graduate/content_original.tex`.

This review bundle intentionally excludes datasets, API credentials, caches, and transient LaTeX build files.
