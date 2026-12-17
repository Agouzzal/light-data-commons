"""Error analysis, step 2: regex cues per paper (cues.py) and MiniLM token counts
(needs transformers), to see whether a cue falls after the 256-token limit.

Input : data (src.evaluation.load_data). Output: features.csv in the folder given
as first argument. Run: see README.md in this folder.
Historical: runs on the 200 pilot papers only (commit cab90ec).
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from cues import CUES
from transformers import AutoTokenizer
from src.evaluation import load_data, build_text
df,y=load_data(); text=build_text(df,False)
tok=AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
LIMIT=256-2  # content tokens kept ([CLS],[SEP] take 2)
rows=[]
for i,t in enumerate(text):
    enc=tok(t, add_special_tokens=False, return_offsets_mapping=True)
    offs=[o[0] for o in enc["offset_mapping"]]; ntok=len(offs)
    cut_char = offs[LIMIT] if ntok>LIMIT else len(t)+1
    r={"pmid":df.pmid[i],"label":y[i],"n_tokens":ntok+2,"truncated":ntok>LIMIT,"kept_frac":min(1,LIMIT/ntok)}
    for name,rx in CUES.items():
        ms=[m.start() for m in rx.finditer(t)]
        r[name]=len(ms)>0
        r[f"{name}_before"]=any(s<cut_char for s in ms)          # visible to SetFit
        r[f"{name}_only_after"]=len(ms)>0 and not r[f"{name}_before"]  # lost by truncation
    aff=str(df.affiliations[i]); r["lmic_aff"]=bool(CUES["lmic"].search(aff))
    mesh=str(df.mesh[i]) if pd.notna(df.mesh[i]) else ""; r["has_mesh"]=bool(mesh); r["lmic_mesh"]=bool(CUES["lmic"].search(mesh))
    r["review_pubtype"]=bool(pd.Series([str(df.pub_types[i])]).str.contains("Review|Meta-Analysis").iloc[0])
    rows.append(r)
F=pd.DataFrame(rows); F.to_csv(sys.argv[1]+"/features.csv",index=False)
print(f"tokens: median {F.n_tokens.median():.0f}, truncated {F.truncated.mean():.0%} ({F.truncated.sum()}), mean kept fraction among truncated {F.kept_frac[F.truncated].mean():.2f}")
print("\nCue prevalence by label (fraction of papers) and loss by truncation:")
print(f"{'cue':>12} | elig(102) not(98) | present but ONLY after token 256 (n, elig/not)")
for c in list(CUES)+["lmic_aff","lmic_mesh"]:
    e=F[c][F.label==1].mean(); n=F[c][F.label==0].mean()
    oa=F.get(f"{c}_only_after")
    extra="" if oa is None else f"{oa.sum():3} ({oa[F.label==1].sum()}/{oa[F.label==0].sum()})"
    print(f"{c:>12} | {e:8.2f} {n:7.2f} | {extra}")
