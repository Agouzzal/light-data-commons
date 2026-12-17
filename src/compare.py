"""
Comparison of all models at IDENTICAL input: title + abstract.

Historical: results/comparison_title_abstract.csv (cited in the report) was computed
on the 200 pilot papers (commit cab90ec). On the current data this script uses the
397 dev papers, needs the SPECTER2 / SetFit dependencies, and overwrites that file.

For the TF-IDF and SPECTER2 models (hand-fixed versions, make_model() of each
file, NOT modified), on the same 5 outer folds:
- precision at 90/95/98 % recall (src/recall_targets.py, thresholds chosen on
  inner training folds only),
- learning curve (F2) on title+abstract (the existing *_learning_curve.csv of
  the TF-IDF models use title+abstract+affiliations+mesh),
- out-of-fold scores, for the error analysis.
Standard metrics are read from the existing results/<model>.csv
("title+abstract" row). SetFit results are read from the files written by
src/models/setfit_minilm.py (run it first).

Run from the repo root:  python -m src.compare
Writes:
    results/comparison_title_abstract.csv
    results/comparison_learning_curve_title_abstract.csv
    results/oof_scores_title_abstract.csv
    results/<model>_recall_targets.csv           (one per baseline)
    results/setfit_minilm_errors.csv             (if SetFit results exist)
"""
import importlib
import os

import numpy as np
import pandas as pd

from src.evaluation import build_text, evaluate_learning_curve, load_data
from src.recall_targets import TARGETS, sklearn_recall_targets

BASELINES = ["logreg_tfidf", "svm_tfidf", "nb_tfidf", "rf_tfidf",
             "logreg_specter2", "svm_specter2", "rf_specter2"]
SETFIT = ["setfit_minilm", "setfit_minilm_tuned", "minilm_frozen_tuned"]
STD_COLS = ["recall", "precision", "f1", "f2", "pr_auc", "accuracy"]


def run_baselines(df, y, X):
    from src.models.rf_specter2 import prepare_cache
    prepare_cache()
    oof = pd.DataFrame({"pmid": df["pmid"], "label": y})
    curves = {}
    for name in BASELINES:
        make_model = importlib.import_module(f"src.models.{name}").make_model
        print(f"== {name}", flush=True)
        table, scores = sklearn_recall_targets(make_model, X, y)
        table.to_csv(f"results/{name}_recall_targets.csv", index=False)
        print(table.to_string(index=False))
        oof[name] = scores
        # evaluate_learning_curve writes results/<name>_learning_curve.csv:
        # use a distinct name so the existing files are NOT overwritten
        lc = evaluate_learning_curve(make_model, f"{name}_title_abstract",
                                     with_extra=False)
        os.remove(f"results/{name}_title_abstract_learning_curve.csv")
        curves[name] = lc.set_index("train_size")["f2"]
    oof.to_csv("results/oof_scores_title_abstract.csv", index=False)
    return curves


def summary_table():
    rows = []
    for name in BASELINES + [f"{b}_tuned" for b in BASELINES] + SETFIT:
        path = f"results/{name}.csv"
        if not os.path.exists(path):
            continue
        std = pd.read_csv(path).set_index("input").loc["title+abstract"]
        row = {"model": name, **{c: std[c] for c in STD_COLS}}
        rt_path = f"results/{name}_recall_targets.csv"
        if os.path.exists(rt_path):
            rt = pd.read_csv(rt_path, dtype=str).set_index("recall_target")
            for t in TARGETS:
                r = rt.loc[f"{t:.2f}"]
                tag = f"R{round(t * 100)}"
                row[f"{tag}_precision"] = r["pooled_precision"]
                row[f"{tag}_recall"] = r["pooled_recall"]
                row[f"{tag}_flagged"] = r["pooled_flagged"]
        rows.append(row)
    return pd.DataFrame(rows)


def error_table(df, y):
    """SetFit (tuned) out-of-fold errors at the default threshold, compared
    with the best TF-IDF and SPECTER2 baselines on the same papers."""
    sf = pd.read_csv("results/setfit_minilm_oof.csv")
    base = pd.read_csv("results/oof_scores_title_abstract.csv")
    assert (sf["pmid"].values == df["pmid"].values).all()
    out = pd.DataFrame({
        "pmid": df["pmid"], "label": y, "title": df["title"],
        "setfit_score": sf["score_tuned"].round(2),
        "setfit_pred": (sf["score_tuned"] >= 0).astype(int),
        "frozen_pred": (sf["score_frozen"] >= 0).astype(int),
        # decision_function >= 0 <=> default prediction for these models
        "logreg_tfidf_pred": (base["logreg_tfidf"] >= 0).astype(int),
        "svm_specter2_pred": (base["svm_specter2"] >= 0).astype(int),
    })
    out["error"] = np.where(out["setfit_pred"] == out["label"], "",
                            np.where(out["label"] == 1, "FN", "FP"))
    errors = out[out["error"] != ""].sort_values(
        ["error", "setfit_score"], ascending=[True, False])
    errors.to_csv("results/setfit_minilm_errors.csv", index=False)

    print("\nErrors (out-of-fold, default threshold), title+abstract")
    for m in ["setfit_pred", "frozen_pred", "logreg_tfidf_pred",
              "svm_specter2_pred"]:
        wrong = out[m] != out["label"]
        fp = (wrong & (out["label"] == 0)).sum()
        fn = (wrong & (out["label"] == 1)).sum()
        both = (wrong & (out["setfit_pred"] != out["label"])).sum()
        print(f"  {m:<20} FP={fp:>3} FN={fn:>3} total={wrong.sum():>3} "
              f"(shared with SetFit: {both})")
    print("Saved results/setfit_minilm_errors.csv")


def main():
    df, y = load_data()
    X = build_text(df, with_extra=False)
    curves = run_baselines(df, y, X)

    lc = pd.DataFrame(curves)
    sf_lc = "results/setfit_minilm_learning_curve.csv"
    if os.path.exists(sf_lc):
        lc["setfit_minilm"] = pd.read_csv(sf_lc).set_index("train_size")["f2"]
    lc.to_csv("results/comparison_learning_curve_title_abstract.csv")
    print("\nLearning curves (F2, title+abstract)")
    print(lc.T.to_string())

    table = summary_table()
    table.to_csv("results/comparison_title_abstract.csv", index=False)
    print("\nComparison (title+abstract; R90/95/98 = pooled values at the "
          "recall target)")
    print(table.to_string(index=False))
    print("Saved results/comparison_title_abstract.csv and "
          "results/comparison_learning_curve_title_abstract.csv")

    if os.path.exists("results/setfit_minilm_oof.csv"):
        error_table(df, y)


if __name__ == "__main__":
    main()
