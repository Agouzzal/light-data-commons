# Results: which papers each file uses

Final labels (500 papers) were merged on 14 December 2026. Not every result could be recomputed on them,
so **do not compare a number of the first group with a number of the last group.**

| Group | Papers | Files |
|---|---|---|
| **Current** | 397 development papers, final labels | `nb_tfidf*`, `logreg_tfidf*`, `svm_tfidf*`, `rf_tfidf*`, `ablation_svm_features*`, `lc500_*`, `finalisation_screening/` (the 197 new papers), `llm_screening/`, `criteria/` |
| **Final test** | 100 test papers, final labels, used twice (SVM, then LLM) | `final_test/`, `llm_screening/final_test/` |
| **End to end** | the 497 annotated papers (dev + test) | `end_to_end_500/` |
| **Full corpus** | 311,196 PubMed records (written by `report/scripts/corpus_numbers.py`) | `corpus/` |
| **Historical, not recomputed** | 200 pilot papers | `*_specter2*`, `specter2_embeddings.npy`, `specter2_index.csv`, `results_setfit_minilm/`, `comparison_title_abstract.csv` |

- `models/`: saved models. `svm_tfidf_extra_hand_original200.joblib` is the SVM trained on the pilot papers, and
  `svm_final_B.*` is the same SVM with its recalibrated thresholds (frozen). `criterion_*.joblib` are the
  per-criterion SVMs.
- `llm_screening/raw/`, `raw_rep2/`, `raw_test/`: cached LLM answers (one JSON per PMID). Every script reads
  them, so no evaluation calls the API again. `run_log_*.json` record the paid runs.
- Three papers added last (41806444, 25194897, 38781369) are in neither the development nor the test set:
  role `extra` in `data/split_500.csv`.
- The commands that write each file are listed in the main [README.md](../README.md), "Reproducing the report".
