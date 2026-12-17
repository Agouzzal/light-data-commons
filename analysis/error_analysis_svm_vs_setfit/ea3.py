"""Error analysis, step 3: cue frequencies by error group and error rate by length.

Inputs: oof_all.csv and features.csv in the folder given as first argument.
Output: printed tables only. Run: see README.md in this folder.
Historical: runs on the 200 pilot papers only (commit cab90ec).
"""
import sys, numpy as np, pandas as pd
S=sys.argv[1]
O=pd.read_csv(f"{S}/oof_all.csv"); F=pd.read_csv(f"{S}/features.csv")
D=O.merge(F.drop(columns="label"),on="pmid")
pos,neg=D.label==1,D.label==0
cues=["lmic","hic","public_db","new_data","nonhuman","review_comp","lmic_mesh","has_mesh"]
def grp(op):
    a,b=D[f"svm_full_flag_{op}"]==1,D[f"setfit_flag_{op}"]==1
    return {"FN both":pos&~a&~b,"FN svm only":pos&~a&b,"FN setfit only":pos&a&~b,"TP both":pos&a&b,
            "FP both":neg&a&b,"FP svm only":neg&a&~b,"FP setfit only":neg&~a&b,"TN both":neg&~a&~b}
for op in ["default","0.95"]:
    print(f"\n=== operating point: {op}  (cue = fraction of papers in the group with the cue)")
    g=grp(op)
    T=pd.DataFrame({k:[m.sum()]+[D.loc[m,c].mean() for c in cues]+[D.loc[m,"n_tokens"].median()] for k,m in g.items()},index=["n"]+cues+["med_tokens"]).T
    print(T.round(2).to_string())
# truncation: error by length tercile, setfit vs svm_ta (same info, no truncation) as control
D["len_bin"]=pd.qcut(D.n_tokens,3,labels=["short","mid","long"])
print("\nDefault-threshold error rate by length tercile (setfit truncated at 256 vs SVM title+abstract = full text, control):")
for b in ["short","mid","long"]:
    m=D.len_bin==b
    e_sf=((D.setfit_flag_default!=D.label)&m).sum()/m.sum(); e_sv=((D.svm_ta_flag_default!=D.label)&m).sum()/m.sum()
    print(f"  {b:5} (n={m.sum()}, tokens {D.n_tokens[m].min()}-{D.n_tokens[m].max()}, kept {D.kept_frac[m].mean():.2f}): setfit err {e_sf:.2f} | svm_ta err {e_sv:.2f}")
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
for b in ["short","mid","long"]:
    m=(D.len_bin==b).values
    print(f"  PR-AUC {b}: setfit {average_precision_score(D.label[m],D.setfit_score[m]):.2f} | svm_ta {average_precision_score(D.label[m],D.svm_ta_score[m]):.2f}")
# per-class score correlation with length, setfit minus svm_ta rank (within fold)
r_sf=D.groupby("fold").setfit_score.rank(pct=True); r_sv=D.groupby("fold").svm_ta_score.rank(pct=True)
for lab in (1,0):
    m=D.label==lab
    print(f"  label={lab}: spearman(n_tokens, rank_setfit - rank_svm_ta) = {spearmanr(D.n_tokens[m],(r_sf-r_sv)[m])[0]:.2f}")
# papers whose cue is only after the cut
cols=[c for c in D.columns if c.endswith("_only_after")]
lost=D[D[cols].any(axis=1)]
print("\nPapers with a cue ONLY after token 256:")
print(lost[["pmid","label","n_tokens"]+[c for c in cols if lost[c].any()]+["setfit_flag_default","svm_ta_flag_default","setfit_flag_0.95","svm_ta_flag_0.95"]].to_string(index=False))
