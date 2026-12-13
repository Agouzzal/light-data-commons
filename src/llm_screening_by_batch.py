"""
LLM vs SVM at the recall targets, split by annotation batch (original 200 /
new 197 dev papers). Same protocol as src/llm_screening_eval.py (10 seeds x
5 folds, thresholds chosen on the training folds only); the pooled values of
each seed are split by batch. NO API call.

Usage: python -m src.llm_screening_by_batch  -> results/llm_screening/by_batch.csv
"""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from src.llm_screening import load_dev
from src.llm_screening_eval import load_llm, at_threshold
from src.models.svm_tfidf_hand import make_model, model_input
from src.recall_targets import INNER_CV, threshold_for_recall
df=load_llm(load_dev()); X=model_input(df,True); y=df.label.values; sl=df.llm_score.values
rows=[]
for seed in range(10):
    ss=np.empty(len(y)); th={(m,t):np.empty(len(y)) for m in 'SL' for t in (0.9,0.95,0.98)}
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y):
        inner=cross_val_predict(make_model(True),X.iloc[tr],y[tr],cv=INNER_CV,method='decision_function')
        ss[te]=make_model(True).fit(X.iloc[tr],y[tr]).decision_function(X.iloc[te])
        for t in (0.9,0.95,0.98):
            th['S',t][te]=threshold_for_recall(inner,y[tr],t); th['L',t][te]=threshold_for_recall(sl[tr],y[tr],t)
    for b in ['original','new']:
        m=(df.batch==b).values
        for t in (0.9,0.95,0.98):
            for mod,s in (('svm',ss),('llm',sl)):
                r=at_threshold(y[m],s[m],th[mod[0].upper(),t][m]); rows.append({'seed':seed,'batch':b,'target':t,'model':mod,**r})
d=pd.DataFrame(rows); out=d.groupby(['batch','target','model'])[['recall','eliminated','fn','precision']].mean().round(3)
print(out); out.to_csv('results/llm_screening/by_batch.csv')
