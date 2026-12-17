# Course report (LaTeX)

- `main.tex`, `references.bib`: the paper (course template, IEEEtran, two columns). Fig. 1 is TikZ inside `main.tex`.
- `IEEEtran.cls`, `IEEEtran.bst`: class and bibliography style needed to compile.
- `figures/`: figures 2, 4 and 5 (PDF). `fig3_eliminated.pdf` is not used in the paper.
- `data/`: numbers computed for the report. `wb_income_fy2026.csv` is the official World Bank income list
  (FY2026, with FY2027 for comparison). `filter_b_query.txt` is the exact Filter B PubMed query.
- `scripts/`: `corpus_numbers.py` (full corpus, needs `data/filter_b/`, writes `results/corpus/`),
  `report_numbers.py` (annotated data), `wb_income.py` (country to income group), `make_figures.py`.

Rebuild the numbers and figures from the repository root (environment of `requirements.txt`):

    python report/scripts/corpus_numbers.py
    python report/scripts/report_numbers.py
    python report/scripts/make_figures.py

Compile with pdfLaTeX + BibTeX (`pdflatex main`, `bibtex main`, `pdflatex main` twice), or upload
`main.tex`, `references.bib`, `IEEEtran.cls`, `IEEEtran.bst` and `figures/` to Overleaf.
