"""Figures of the report (PDF, single-column width 3.4 in), in one style.

Style: STIXGeneral 8 pt, TrueType fonts in the PDF (fonttype 42), no top/right
spines, light horizontal grid only, colours navy #0B2545, blue #1F5FAD,
rust #C2672B, grey #9CA3AF; no text inside the plots except values on bars.

Run from the repository root, after report/scripts/report_numbers.py and
report/scripts/corpus_numbers.py:
    python report/scripts/make_figures.py

Writes report/figures/fig2_pr_dev.pdf, fig3_eliminated.pdf (not used in the
paper) and fig5_rejection_reasons.pdf. fig4_confusion_stage2.pdf is kept as it
is and only regenerated with REGEN_FIG4=1 (original code and style). Fig. 1 of
the paper is drawn in TikZ inside main.tex.
Needs matplotlib, pandas, numpy and scikit-learn.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from sklearn.metrics import precision_recall_curve   # noqa: E402

OUT = "report/figures"
os.makedirs(OUT, exist_ok=True)
PREVIEW = os.environ.get("PREVIEW_DIR")      # optional PNG copies, for a quick look
W = 3.4
NAVY, BLUE, RUST, GREY = "#0B2545", "#1F5FAD", "#C2672B", "#9CA3AF"
STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": False, "grid.color": "#E5E7EB", "grid.linewidth": 0.5,
}


def hgrid(ax):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    if PREVIEW:
        fig.savefig(f"{PREVIEW}/{name}.png", dpi=200)
    plt.close(fig)


with plt.rc_context(STYLE):
    # -------------------------------------------------------------- Fig. 2: PR curves (dev, OOF)
    llm = pd.read_csv("results/llm_screening/per_paper.csv")          # 397 dev papers
    abl = pd.read_csv("results/ablation_svm_features_oof.csv")        # same 397, OOF seed 0
    d = llm.merge(abl[["pmid", "svm_tfidf_extra_tuned"]], on="pmid")
    assert len(d) == 397
    curves = [("Zero-shot LLM (score)", d["llm_score"].clip(0, 1), NAVY, "-"),
              ("SVM, TF-IDF + features", d["svm_score_oof_seed0"], RUST, "-"),
              ("SVM, TF-IDF", d["svm_tfidf_extra_tuned"], GREY, "--")]
    fig, ax = plt.subplots(figsize=(W, 2.3))
    hgrid(ax)
    for name, s, c, ls in curves:
        p, r, _ = precision_recall_curve(d["label"], s)
        ax.plot(r, p, color=c, ls=ls, lw=1.2, label=name)
    ax.axvline(0.98, color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0.45, 1.02)
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout(pad=0.3)
    save(fig, "fig2_pr_dev")

    # -------------------------------------------------------------- Fig. 3 (not in the paper)
    cv = pd.read_csv("results/llm_screening/cv_per_seed.csv")         # 5 folds x 10 seeds
    ft = pd.read_csv("results/llm_screening/final_test/results.csv")   # 100 test papers
    targets = [0.90, 0.95, 0.98]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    hgrid(ax)
    for model, lab, c, mk, off in [("llm", "LLM", NAVY, "o", -0.002), ("svm", "SVM", RUST, "s", 0.002)]:
        x = cv[cv["model"] == model]
        col = [f"eliminated_r{int(t * 100)}" for t in targets]
        mean = [100 * x[k].mean() for k in col]
        lo = [100 * x[k].min() for k in col]
        hi = [100 * x[k].max() for k in col]
        ax.errorbar(np.array(targets) + off, mean, yerr=[np.subtract(mean, lo), np.subtract(hi, mean)],
                    color=c, marker=mk, ms=4, lw=1.2, capsize=2, label=f"{lab}, development")
        t = ft[ft["model"] == ("LLM" if model == "llm" else "SVM B")].dropna(subset=["target"])
        ax.plot(t["target"] + off, 100 * t["eliminated"], ls="none", marker=mk, ms=5,
                mfc="white", mec=c, mew=1.2, label=f"{lab}, test")
    ax.set_xticks(targets, ["90%", "95%", "98%"])
    ax.set_xlabel("Recall target")
    ax.set_ylabel("Papers eliminated (%)")
    ax.set_ylim(0, 55)
    ax.legend(frameon=False, ncol=2, loc="lower left")
    fig.tight_layout(pad=0.3)
    save(fig, "fig3_eliminated")

    # -------------------------------------------------------------- Fig. 5: rejection reasons (corpus)
    rr = pd.read_csv("results/corpus/rejection_reasons.csv")
    rr = rr[rr["kind"] == "exclusive combination"].sort_values("papers")
    fig, ax = plt.subplots(figsize=(W, 2.0))
    y = np.arange(len(rr))
    colors = [GREY if c.startswith("No") else (NAVY if "+" in c or c == "All three" else BLUE)
              for c in rr["combination"]]
    ax.barh(y, rr["papers"], color=colors, height=0.66)
    for yi, (n, s) in enumerate(zip(rr["papers"], rr["share_pct"])):
        ax.text(n + 800, yi, f"{n:,} ({s:.1f}%)", va="center", fontsize=8)
    ax.set_yticks(y, rr["combination"].str.replace("new dataset", "dataset")
                  .str.replace("New dataset", "Dataset"))
    ax.set_xlim(0, 1.36 * rr["papers"].max())
    ax.set_xticks([0, 10000, 20000, 30000, 40000, 50000], ["0", "10k", "20k", "30k", "40k", "50k"])
    ax.set_xlabel("Papers excluded (score < 0.05)")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.3)
    save(fig, "fig5_rejection_reasons")

# ------------------------------------------------------------------ Fig. 4 (kept as it is unless asked)
if os.environ.get("REGEN_FIG4") == "1":
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "pdf.fonttype": 42}):
        cm = pd.read_csv("report/data/stage2_confusion_test100.csv", index_col=0)
        order_r = ["open", "in_paper", "on_request", "restricted", "not_available",
                   "not_applicable", "not_mentioned"]
        order_c = order_r + ["other"]
        cm = cm.reindex(index=order_r, columns=order_c, fill_value=0)
        short = {"open": "open", "in_paper": "in paper", "on_request": "on request",
                 "restricted": "restricted", "not_available": "not avail.",
                 "not_applicable": "not applic.", "not_mentioned": "no statem.", "other": "other"}
        fig, ax = plt.subplots(figsize=(W, 2.7))
        ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=cm.values.max() * 1.3)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                v = cm.values[i, j]
                if v:
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=7,
                            color="white" if v > 9 else "black")
        ax.set_xticks(range(len(order_c)), [short[c] for c in order_c], rotation=40, ha="right")
        ax.set_yticks(range(len(order_r)), [short[c] for c in order_r])
        ax.set_xlabel("Pipeline category (end to end)")
        ax.set_ylabel("Manual category")
        ax.spines[:].set_visible(False)
        fig.tight_layout(pad=0.3)
        save(fig, "fig4_confusion_stage2")

print("figures written to", OUT, sorted(os.listdir(OUT)))
