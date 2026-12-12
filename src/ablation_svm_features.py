"""
Ablation: SVM TF-IDF with / without affiliations+MeSH and handcrafted features,
compared with the Logistic Regression V2. Same folds and protocol as every
other model of the repository:
- outer folds: evaluation.CV (5-fold, seed 0); metrics: evaluation.METRICS
  at the default threshold (decision >= 0);
- tuned versions: evaluation.tuned() (inner 3-fold CV, PR-AUC);
- recall targets 90/95/98 %: src/recall_targets.py (thresholds chosen on
  inner out-of-fold scores of the training papers only);
- "eliminated" = share of papers the filter would discard (not flagged).

Models
  svm (hand-fixed, = svm_tfidf.make_model settings), 4 variants:
      tfidf | tfidf_extra | tfidf_hand | tfidf_extra_hand
  svm tuned (same grid as svm_tfidf), same 4 variants
  logreg_v2 (tuned, as V2 is defined): TF-IDF + handcrafted features

Run from the repo root (~5-10 min):  python -m src.ablation_svm_features
Writes (results/):
  svm_tfidf_hand.csv, svm_tfidf_hand_tuned.csv, logreg_tfidf_v2_tuned.csv
      standard tables, same format as results/<model>.csv
  ablation_svm_features.csv              one row per model/variant
  ablation_svm_features_recall_targets.csv
  ablation_svm_features_paired.csv       per-fold paired differences
  ablation_svm_features_oof.csv          out-of-fold scores
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, fbeta_score,
                             precision_score, recall_score)

from src.evaluation import CV, load_data, tuned
from src.models import logreg_tfidf_v2 as lr2
from src.models import svm_tfidf_hand as svm
from src.recall_targets import (TARGETS, at_threshold, sklearn_recall_folds,
                                summarize)

INPUT_NAME = {False: "title+abstract", True: "title+abstract+affiliations+mesh"}


def specs(df):
    """name -> (make_model, X, description)."""
    out = {}
    for tuned_ in (False, True):
        for variant, (extra, hand) in svm.VARIANTS.items():
            make = (lambda h=hand: svm.make_model(h))
            if tuned_:
                make = tuned(make, svm.PARAM_GRID)
            name = f"svm_{variant}" + ("_tuned" if tuned_ else "")
            out[name] = (make, svm.model_input(df, extra), variant, tuned_)
    out["logreg_v2_tuned"] = (tuned(lr2.make_model, lr2.PARAM_GRID),
                              lr2.model_input(df), "tfidf_hand", True)
    return out


def fold_metrics(folds, y):
    """Per-fold metrics: default threshold + every recall target."""
    rows = []
    for k, f in enumerate(folds):
        y_te, s = y[f["test_idx"]], f["test_scores"]
        pred = (s >= 0).astype(int)
        row = {"fold": k, "pr_auc": average_precision_score(y_te, s),
               "precision": precision_score(y_te, pred, zero_division=0),
               "recall": recall_score(y_te, pred),
               "f2": fbeta_score(y_te, pred, beta=2),
               "eliminated": 1 - pred.mean()}
        for t in TARGETS:
            p, r, fl, _ = at_threshold(s, y_te, f["thresholds"][t])
            tag = f"R{round(t * 100)}"
            row.update({f"{tag}_precision": p, f"{tag}_recall": r,
                        f"{tag}_eliminated": 1 - fl})
        rows.append(row)
    return pd.DataFrame(rows)


def ms(v):
    return f"{np.mean(v):.3f} ± {np.std(v):.3f}"


def main():
    df, y = load_data()
    per_fold, rt_tables, oof = {}, [], pd.DataFrame({"pmid": df["pmid"],
                                                     "label": y})
    for name, (make, X, variant, tuned_) in specs(df).items():
        print(f"== {name}", flush=True)
        # The decision scores of the outer models are the same ones that
        # evaluation.evaluate() would use (same folds, same estimator).
        folds, scores = sklearn_recall_folds(make, X, y)
        oof[name] = scores
        per_fold[name] = fold_metrics(folds, y)
        rt = summarize(folds, y)
        rt.insert(0, "model", name)
        rt_tables.append(rt)
        print(per_fold[name][["pr_auc", "precision", "recall", "f2"]]
              .mean().round(3).to_dict())

    # ---- summary table (mean ± std over folds; pooled missed at targets)
    rt_all = pd.concat(rt_tables, ignore_index=True)
    rows = []
    for name, (make, X, variant, tuned_) in specs(df).items():
        pf = per_fold[name]
        row = {"model": name, "variant": variant, "tuned": tuned_}
        for c in ["pr_auc", "precision", "recall", "f2", "eliminated"]:
            row[c] = ms(pf[c])
        for t in TARGETS:
            tag = f"R{round(t * 100)}"
            r = rt_all[(rt_all.model == name)
                       & (rt_all.recall_target == f"{t:.2f}")].iloc[0]
            row[f"{tag}_precision"] = ms(pf[f"{tag}_precision"])
            row[f"{tag}_recall"] = ms(pf[f"{tag}_recall"])
            row[f"{tag}_eliminated"] = ms(pf[f"{tag}_eliminated"])
            row[f"{tag}_missed"] = r["pooled_missed"]
        rows.append(row)
    table = pd.DataFrame(rows)

    # ---- paired per-fold differences (same folds -> paired comparison)
    pairs = [("svm_tfidf_extra", "svm_tfidf", "+affiliations+mesh"),
             ("svm_tfidf_hand", "svm_tfidf", "+hand"),
             ("svm_tfidf_extra_hand", "svm_tfidf_extra", "+hand (with extra)"),
             ("svm_tfidf_extra_hand", "svm_tfidf", "+extra+hand"),
             ("svm_tfidf_hand_tuned", "svm_tfidf_tuned", "+hand (tuned)"),
             ("svm_tfidf_extra_hand_tuned", "svm_tfidf_extra_tuned",
              "+hand (with extra, tuned)"),
             ("logreg_v2_tuned", "svm_tfidf_hand", "LogReg V2 - SVM hand"),
             ("logreg_v2_tuned", "svm_tfidf_extra_hand",
              "LogReg V2 - SVM extra+hand")]
    cols = ["pr_auc", "f2"] + [f"R{round(t * 100)}_{m}" for t in TARGETS
                               for m in ("precision", "eliminated")]
    prow = []
    for a, b, label in pairs:
        d = per_fold[a][cols] - per_fold[b][cols]
        prow.append({"comparison": label, "a": a, "b": b,
                     **{c: f"{d[c].mean():+.3f} ± {d[c].std():.3f} "
                           f"({(d[c] > 0).sum()}/5 >0)" for c in cols}})
    paired = pd.DataFrame(prow)

    # ---- standard tables in the usual results/<model>.csv format
    def std_table(names):
        out = []
        for name in names:
            pf = per_fold[name]
            extra = "extra" in name
            out.append({"input": INPUT_NAME[extra] + (" (V2 text)" if
                                                      "logreg" in name else ""),
                        **{c: f"{pf[c].mean():.2f} ± {pf[c].std():.2f}"
                           for c in ["recall", "precision", "f2", "pr_auc"]}})
        return pd.DataFrame(out)

    std_table(["svm_tfidf_hand", "svm_tfidf_extra_hand"]).to_csv(
        "results/svm_tfidf_hand.csv", index=False)
    std_table(["svm_tfidf_hand_tuned", "svm_tfidf_extra_hand_tuned"]).to_csv(
        "results/svm_tfidf_hand_tuned.csv", index=False)
    std_table(["logreg_v2_tuned"]).to_csv("results/logreg_tfidf_v2_tuned.csv",
                                          index=False)
    table.to_csv("results/ablation_svm_features.csv", index=False)
    rt_all.to_csv("results/ablation_svm_features_recall_targets.csv",
                  index=False)
    paired.to_csv("results/ablation_svm_features_paired.csv", index=False)
    oof.to_csv("results/ablation_svm_features_oof.csv", index=False)

    pd.set_option("display.width", 250)
    print("\nAblation (mean ± std over the 5 outer folds; *_missed = eligible "
          "papers missed, pooled, out of 102)")
    print(table.to_string(index=False))
    print("\nPaired per-fold differences (a - b)")
    print(paired.to_string(index=False))
    print("\nSaved results/ablation_svm_features*.csv, svm_tfidf_hand*.csv, "
          "logreg_tfidf_v2_tuned.csv")


if __name__ == "__main__":
    main()
