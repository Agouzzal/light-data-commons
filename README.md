# Finding health datasets from low- and middle-income countries in PubMed

We screen 311,196 PubMed records (the "Filter B" query) for papers that describe a **new human-health
dataset collected in a low- or middle-income country (LMIC)**. A zero-shot LLM (Claude Haiku 5.5) ranks
the records against TF-IDF baselines (stage 1). For the papers it keeps, rules then read the
data-availability statement of the open full text (stage 2), and the result is one "DataCard" per
dataset whose data are on request or restricted. The course report is in [report/](report/).

## Repository structure

```
README.md, requirements.txt, .gitignore
data/                     annotated data (500 papers) and stage-2 annotation, see "Data"
src/                      all pipeline code, run as modules: python -m src.<name>
  models/                 stage-1 baselines (TF-IDF + NB / LogReg / RF / SVM, SPECTER2, SetFit)
  evaluation.py, recall_targets.py, features.py      shared CV protocol, recall-target thresholds, handcrafted features
  llm_screening*.py, llm_final_test.py, llm_variability.py   zero-shot LLM screening and its evaluation
  final_test.py, finalisation_screening.py, learning_curve_500.py, ablation_svm_features.py, criterion_models.py
  fetch_availability*.py, availability_rules.py, extract_availability_details.py,
  classify_supplements.py, availability_decision.py, test_availability.py, end_to_end_500.py   stage 2
  screen_filter_b.py, screen_filter_b_loop.py        stage 1 on the full corpus (Batch API)
  datacards_v1.py, datacards_llm.py, catalogue/      DataCards and a local catalogue to browse them
  build_reason_labels.py, fetch_pubmed.py, sample_new_pmids.py, build_dataset_500.py, merge_labels_500.py
                          how the annotated data set was built (provenance, see "Data")
schemas/datacard.schema.json   JSON schema of a DataCard
results/                  outputs of the experiments (CSV / JSON), cached LLM answers, saved models
report/                   LaTeX report, its figures, data and scripts (report/README.md)
analysis/                 working notes (in French) and the pilot error analysis SVM vs SetFit
```

## Installation

Python 3.14 (tested on Windows 11). From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Every command below is run from the repository root. Two environment variables are used:

- `ANTHROPIC_API_KEY`: only for the **paid** steps (marked PAID below). Without it, nothing can be billed.
- `NCBI_EMAIL`: set it to your own e-mail before running `fetch_pubmed`, `fetch_availability` or
  `test_availability`, which send it to NCBI as the contact address NCBI asks API users for:

  ```bash
  set NCBI_EMAIL=you@example.org        # Windows (cmd);  macOS/Linux: export NCBI_EMAIL=you@example.org
  ```

Optional: the SPECTER2 and SetFit models (pilot only, see "Historical results") also need
`pip install -r requirements-embeddings.txt` (torch, transformers, adapters, setfit; unpinned because the
versions used were not recorded).

## Data

**In the repository (`data/`)**

| File | Content |
|---|---|
| `labels.csv` | final label of the 500 annotated papers (1 eligible / 0 not) |
| `labels_reasons.csv` | the same papers, with which criterion fails (health, LMIC, new dataset) |
| `sheet_export.csv`, `ANNOTATION_RULES.md` | raw annotation sheet and annotation rules |
| `labeled_500.csv` | PubMed metadata (title, abstract, affiliations, MeSH, ...) + label + batch |
| `split_500.csv` | role of each paper: `dev` (397), `test` (100), `extra` (3) |
| `labeled.csv`, `new_sample_300.csv`, `new_sample_300_pmids.txt` | the same metadata as fetched, and the second sample of 300 papers |
| `availability_statements.csv`, `availability_annotation.csv` | stage-2 statements and their manual category |
| `annotation_partie2_verifiee.xlsx`, `annotation_partie2_resultats*.xlsx` | verified stage-2 sample (100 papers) and the scores of the scripts on it |

The metadata are public PubMed records; affiliations include published author e-mail addresses.

**Not in the repository** (too large; listed in `.gitignore`):

- `data/filter_b/`: the full corpus run (311,196 PMIDs, PubMed metadata, batch requests, LLM answers,
  screening export, stage-2 outputs, DataCards).
- `data/raw/`: cached full-text XML.

**Rebuilding `data/filter_b/`.** The exact query is [report/data/filter_b_query.txt](report/data/filter_b_query.txt).
Its SHA-256, without the final newline, is `7a67c4cb…`, the value recorded in `data/filter_b/collect.json`.
PubMed changes over time, so a new ESearch can return a slightly different set. To screen the same records,
pass the frozen PMID list with `--from-file`.

```bash
# Stage 1: LLM screening with the Message Batches API
python -m src.screen_filter_b collect               # ESearch with the query (or: collect --from-file data/filter_b/pmids.txt)
python -m src.screen_filter_b prepare               # PubMed metadata + batch request files (free)
python -m src.screen_filter_b estimate              # cost estimate, no API call
python -m src.screen_filter_b_loop --yes --budget-usd 70    # PAID: submit, poll, fetch, retry, export
#   (or by hand: submit --yes --budget-usd X, status, fetch, retry, export)
# Stage 2: full text and data-availability statements (free, NCBI / Europe PMC)
python -m src.fetch_availability_bulk run
python -m src.fetch_availability_bulk europepmc
python -m src.fetch_availability_bulk export
python -m src.availability_rules --data data/filter_b/availability/availability_statements_filter_b.csv --out data/filter_b/availability/availability_classified_filter_b.csv
python -m src.extract_availability_details
python -m src.classify_supplements
python -m src.availability_decision
# DataCards
python -m src.datacards_v1                          # one card per on-request / restricted paper (free)
python -m src.datacards_llm prepare --set all       # then: estimate, submit --set all --yes --budget-usd X (PAID), status, fetch, merge
```

Adding `--fake` to `screen_filter_b` replaces the API by a local simulator (free dry run). Use it
with another `--root` folder so that the real run is not touched.

**Paid steps and what they cost us**

| Step | Cost |
|---|---|
| LLM study on the 497 annotated papers (`python -m src.llm_screening run --yes --target dev / dev_rep2 / test`) | US$0.32 (answers cached in `results/llm_screening/raw*`, so re-running costs nothing) |
| Corpus screening (`src.screen_filter_b` / `src.screen_filter_b_loop`, Batch API) | US$55.81 |
| DataCards LLM enrichment (`src.datacards_llm submit`) | US$13.41 |

With a US$0.036 pilot, screening cost US$56.16 in total, as in the report.

**How the annotated data were built** (already done; these scripts overwrite files in `data/`):
`build_reason_labels` (annotation sheet → `labels.csv`, `labels_reasons.csv`), `sample_new_pmids` (second
sample), `fetch_pubmed` (PubMed metadata), `build_dataset_500`,
`merge_labels_500` (→ `labeled_500.csv`, `split_500.csv`).

## Reproducing the report

All commands are free: LLM answers are read from the cache.

| Report item | Command | Output |
|---|---|---|
| Table I (PR-AUC, dev) | `python -m src.models.nb_tfidf --tuned` (same for `logreg_tfidf`, `rf_tfidf`, `svm_tfidf`); `python -m src.ablation_svm_features`; LLM row: `python -m src.llm_screening_eval` | `results/<model>_tuned.csv`, `results/ablation_svm_features*.csv`, `results/llm_screening/summary.csv` |
| Learning curve, SVM retrained on new papers (Sec. IV-A) | `python -m src.learning_curve_500`; `python -m src.finalisation_screening` | `results/lc500_*.csv`, `results/finalisation_screening/` |
| Table II (work saved, dev and test) | `python -m src.llm_screening_eval`; `python -m src.final_test`; `python -m src.llm_final_test evaluate` | `results/llm_screening/`, `results/final_test/`, `results/llm_screening/final_test/` |
| LLM run-to-run agreement | `python -m src.llm_variability` | `results/llm_screening/variability_*.csv` |
| Table III (per-criterion SVMs) | `python -m src.criterion_models` | `results/criteria/`, `results/models/criterion_*.joblib` |
| Stage 2 on the 100 verified papers, Fig. 4 data | `python -m src.test_availability`; `python report/scripts/report_numbers.py` | `report/data/stage2_*.{json,csv}`, `rules_blind70.json` |
| End to end on the 497 annotated papers | `python -m src.end_to_end_500` (downloads full texts, free) | `results/end_to_end_500/` |
| Exploration numbers, ethics on the annotated papers | `python report/scripts/report_numbers.py` | `report/data/eda_500.json`, `ethics_income_group.csv` |
| Fig. 1 numbers, full-corpus numbers, Fig. 5 data, ethics on the corpus (needs `data/filter_b/`) | `python report/scripts/corpus_numbers.py` | `results/corpus/` |
| Figures 2 and 5 (Fig. 4 with `REGEN_FIG4=1`) | `python report/scripts/make_figures.py` | `report/figures/` |
| "63 % of eligible pilot papers name an LMIC" | pilot error analysis, see [analysis/error_analysis_svm_vs_setfit/README.md](analysis/error_analysis_svm_vs_setfit/README.md) | `analysis/error_analysis_svm_vs_setfit/` |

Notes:
- The final SVM and the LLM thresholds are frozen (`results/models/svm_final_B.*`,
  `results/llm_screening/frozen_thresholds.json`). The scripts load them when they exist and never recompute them.
- `test_availability` writes to `results/part2_test/annotation_partie2_resultats.xlsx`. The tracked
  `data/annotation_partie2_resultats.xlsx` is not overwritten. The "Scores" sheet is computed by Excel
  formulas, so open and save the file in Excel or LibreOffice to update it.

**Historical results (200 pilot papers).** The report mentions that SPECTER2 and SetFit
ranked below TF-IDF on the pilot papers (PR-AUC 0.65–0.79 vs 0.74–0.79). Those numbers are in
`results/comparison_title_abstract.csv`, `results/*_specter2*.csv` and
`results/results_setfit_minilm/results-2/`. They were computed on the 200 pilot papers (commit `cab90ec`)
with `python -m src.compare`, `src/models/*_specter2.py` and `src/models/setfit_minilm.py`, and were not
recomputed on the final labels. Running these scripts now uses the 397 dev papers. They then overwrite
those files with numbers that differ from the report.

## Privacy

`data/filter_b/`, `data/raw/`, the DataCards and the catalogue built from them
(`python src/catalogue/build_index.py`, then `python src/catalogue/server.py --open`) contain published author
names and e-mail addresses. They are for the research team only: do not publish or commit them.
