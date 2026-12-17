# Error analysis: SVM TF-IDF vs SetFit tuned (out-of-fold)

**Historical, 200 pilot papers.** These scripts ran on the pilot data (commit `cab90ec`). On the current
data (397 dev papers) `ea1.py` stops, because the SetFit scores cover only the 200 pilot papers. The outputs
(`oof_all.csv`, `features.csv`) are kept: the report's "63 % of eligible pilot papers name an LMIC"
is the `lmic` cue among the 102 eligible papers of `features.csv` (62.7 %).

Analysis only (no model is trained here except the SVM refits needed to get
out-of-fold scores). Same 5 outer folds as `src/evaluation.py`; recall-target
thresholds chosen on inner training folds only (`src/recall_targets.py`).

Inputs: SetFit Colab run in `results/results_setfit_minilm/results-2/`.

| File | Content |
|---|---|
| `ea1.py` | OOF scores + flags (default, 90/95/98 % recall) for `svm_tfidf` (title+abstract+affiliations+MeSH = `svm_full`, and title+abstract = `svm_ta`) and SetFit tuned; error overlaps; score correlations; rank-average indicator. Writes `oof_all.csv`. |
| `cues.py` | Heuristic regex cue detectors (LMIC / high-income country, public database, secondary data, new data collection, non-human, review/computational). Approximate, analysis only. |
| `ea2.py` | Cues per paper + MiniLM token counts + whether a cue appears only after token 256. Writes `features.csv`. |
| `ea3.py` | Cues by error group, error rate by length tercile (truncation), papers whose cue is lost by truncation. |

Rerun from the repo root:

    S=analysis/error_analysis_svm_vs_setfit PYTHONPATH=. .venv/bin/python analysis/error_analysis_svm_vs_setfit/ea1.py
    PYTHONPATH=. .venv/bin/python analysis/error_analysis_svm_vs_setfit/ea2.py analysis/error_analysis_svm_vs_setfit
    .venv/bin/python analysis/error_analysis_svm_vs_setfit/ea3.py analysis/error_analysis_svm_vs_setfit

## Key observations (2026-12-12)

- PR-AUC (mean over folds): svm_full 0.84, svm_ta 0.78, SetFit tuned 0.79
  (SetFit = SVM at identical input, does not beat it).
- Error overlap svm_full vs SetFit (FN of 102 eligible / FP of 98 not eligible):
  default 21/25 FN (15 shared), 28/34 FP (12 shared); at 90 % recall 45/53 FP
  shared; at 95 % 53 shared; at 98 % 67 shared. Errors are complementary at the
  default threshold, mostly shared at high recall.
- At equal reading budget, rank-average / max of the two scores gains at most
  1-2 eligible papers (noise). Rank-average PR-AUC 0.845 vs 0.840.
- Shared FN: imaging / deep learning / omics papers on the authors' own
  hospital data (often China, Turkey) without an LMIC country in the abstract.
  Only 63 % of eligible papers name an LMIC country in title+abstract;
  affiliations do not discriminate (LMIC affiliation 95 % vs 89 %).
- Shared FP: high-income country (Taiwan, Japan, US), named study / public or
  surveillance data (DISCOVER, DHS, sentinel surveillance), outside "human
  health" per the annotation rules (nurses' professional values), animals.
- SetFit-only FP at 95 %: non-human (plants, cattle, forests);
  SVM-only FP: bioinformatics / segmentation on public data.
- Truncation (256 tokens): 96 % of papers truncated (59 % of text kept), but
  the first cue of a criterion is after token 256 in only 11 papers. SetFit's
  gap vs the SVM (same input) does not depend on length (Spearman 0.01);
  its largest deficit is on the shortest papers. No measurable effect.
