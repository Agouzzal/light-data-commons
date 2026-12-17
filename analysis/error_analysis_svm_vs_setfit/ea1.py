"""Error analysis, step 1 (pilot papers): out-of-fold scores and flags of the SVM
(with and without affiliations + MeSH) and of tuned SetFit; error overlaps.

Inputs : data (src.evaluation.load_data), results/results_setfit_minilm/results-2/
         setfit_minilm_oof.csv and setfit_minilm_cv/fold*.json
Output : oof_all.csv in this folder. Run: see README.md in this folder.
Historical: runs on the 200 pilot papers only (commit cab90ec).
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict
from src.evaluation import CV, load_data, build_text
from src.recall_targets import INNER_CV, TARGETS, threshold_for_recall
from src.models.svm_tfidf import make_model
R="results/results_setfit_minilm/results-2"
df,y=load_data(); n=len(y)
folds=list(CV.split(build_text(df,False),y))
fold_of=np.empty(n,int)
for k,(tr,te) in enumerate(folds): fold_of[te]=k
# decision per operating point: dict op -> bool array (flagged)
def svm_preds(extra):
    X=build_text(df,extra); s=np.empty(n); flags={op:np.zeros(n,bool) for op in ["default",*TARGETS]}
    for tr,te in folds:
        inner=cross_val_predict(make_model(),X.iloc[tr],y[tr],cv=INNER_CV,method="decision_function")
        st=make_model().fit(X.iloc[tr],y[tr]).decision_function(X.iloc[te]); s[te]=st
        flags["default"][te]=st>=0
        for t in TARGETS: flags[t][te]=st>=threshold_for_recall(inner,y[tr],t)
    return s,flags
def setfit_preds():
    o=pd.read_csv(f"{R}/setfit_minilm_oof.csv"); s=o.score_tuned.values; flags={"default":s>=0}
    for t in TARGETS:
        f=np.zeros(n,bool)
        for k,(tr,te) in enumerate(folds):
            thr=json.load(open(f"{R}/setfit_minilm_cv/fold{k}.json", encoding="utf-8"))["models"]["tuned"]["thresholds"][str(t)]
            f[te]=s[te]>=thr
        flags[t]=f
    return s,flags
models={"svm_full":svm_preds(True),"svm_ta":svm_preds(False),"setfit":setfit_preds()}
out=pd.DataFrame({"pmid":df.pmid,"label":y,"fold":fold_of})
for m,(s,fl) in models.items():
    out[f"{m}_score"]=s
    for op,f in fl.items(): out[f"{m}_flag_{op}"]=f.astype(int)
out.to_csv(f"{__import__('os').environ['S']}/oof_all.csv",index=False)
pos,neg=y==1,y==0
print("PR-AUC (pooled OOF):",{m:round(average_precision_score(y,s),3) for m,(s,_) in models.items()})
for a in ["svm_full","svm_ta"]:
    sa,sb=models[a][0],models["setfit"][0]
    print(f"Spearman {a} vs setfit: all {spearmanr(sa,sb)[0]:.2f} | eligible {spearmanr(sa[pos],sb[pos])[0]:.2f} | not {spearmanr(sa[neg],sb[neg])[0]:.2f}")
for a in ["svm_full","svm_ta"]:
    print(f"\n===== {a} (A) vs setfit (B)")
    print(f"{'op':>8} | FN_A FN_B both onlyA onlyB | FP_A FP_B both onlyA onlyB | flagA flagB | OR: FN flag | AND: FN flag")
    for op in ["default",*TARGETS]:
        fa,fb=models[a][1][op],models["setfit"][1][op]
        fnA,fnB=pos&~fa,pos&~fb; fpA,fpB=neg&fa,neg&fb
        orf,andf=fa|fb,fa&fb
        print(f"{str(op):>8} | {fnA.sum():4} {fnB.sum():4} {(fnA&fnB).sum():4} {(fnA&~fnB).sum():5} {(fnB&~fnA).sum():5} | {fpA.sum():4} {fpB.sum():4} {(fpA&fpB).sum():4} {(fpA&~fpB).sum():5} {(fpB&~fpA).sum():5} | {fa.sum():5} {fb.sum():5} | {(pos&~orf).sum():3} {orf.sum():4} | {(pos&~andf).sum():3} {andf.sum():4}")
# threshold-free complementarity indicator: within-fold rank average (no labels, no fitted params)
for a in ["svm_full","svm_ta"]:
    ra=out.groupby("fold")[f"{a}_score"].rank(pct=True); rb=out.groupby("fold")["setfit_score"].rank(pct=True)
    avg=(ra+rb)/2
    aps=[average_precision_score(y[fold_of==k],avg[fold_of==k]) for k in range(5)]
    apa=[average_precision_score(y[fold_of==k],models[a][0][fold_of==k]) for k in range(5)]
    apb=[average_precision_score(y[fold_of==k],models["setfit"][0][fold_of==k]) for k in range(5)]
    print(f"\nPer-fold PR-AUC  {a}: {np.mean(apa):.3f}±{np.std(apa):.3f} | setfit {np.mean(apb):.3f}±{np.std(apb):.3f} | rank-avg {np.mean(aps):.3f}±{np.std(aps):.3f}  folds:",np.round(aps,2),np.round(apa,2))
