"""Reproducible RF tuning with chronological validation; do not include outcome-side features."""
from pathlib import Path
import json, sys
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'model'))
from us17_preprocess import US17Preprocessor, INPUT_TRAITS
D=pd.read_csv(ROOT/'data/US20_train.csv'); target='label_h2'
train=D[D.t0_year<2008].copy(); valid=D[D.t0_year==2008].copy()
assert len(train)>0 and len(valid)>0 and train.id.is_unique and valid.id.is_unique
p=US17Preprocessor(kind='tree',check_train_ids=False).fit(train[['id']+INPUT_TRAITS]); x=p.transform(train[['id']+INPUT_TRAITS]); xv=p.transform(valid[['id']+INPUT_TRAITS]); y=train[target].astype(int); yv=valid[target].astype(int)
configs=[dict(n_estimators=250,min_samples_leaf=5,max_depth=12,max_features='sqrt'),dict(n_estimators=250,min_samples_leaf=10,max_depth=14,max_features=.8),dict(n_estimators=250,min_samples_leaf=20,max_depth=10,max_features=.8),dict(n_estimators=250,min_samples_leaf=5,max_depth=None,max_features=.8),dict(n_estimators=250,min_samples_leaf=15,max_depth=None,max_features='sqrt')]
def metrics(pred):
 return dict(roc_auc=round(roc_auc_score(yv,pred),5),average_precision=round(average_precision_score(yv,pred),5),brier=round(brier_score_loss(yv,pred),6),log_loss=round(log_loss(yv,np.clip(pred,1e-8,1-1e-8)),5),prediction_min=round(float(min(pred)),5),prediction_max=round(float(max(pred)),5),prediction_std=round(float(np.std(pred)),5),unique_2dp=int(len(set(np.round(pred*100,2)))))
rows=[]
for i,cfg in enumerate(configs):
 m=RandomForestClassifier(**cfg,random_state=42,n_jobs=-1,class_weight=None);m.fit(x,y);pred=m.predict_proba(xv)[:,1];rows.append(dict(candidate=i+1,**cfg,**metrics(pred)));print(rows[-1],flush=True)
# Choose by Brier score, with discrimination tracked separately; do not choose by spread.
best=min(rows,key=lambda r:r['brier']);cfg=configs[best['candidate']-1]
fullp=US17Preprocessor(kind='tree',check_train_ids=False).fit(D[['id']+INPUT_TRAITS]);fullx=fullp.transform(D[['id']+INPUT_TRAITS]);m=RandomForestClassifier(**cfg,random_state=42,n_jobs=-1);m.fit(fullx,D[target].astype(int))
joblib.dump(dict(model=m,preprocessor=fullp,feature_columns=list(fullx.columns),target=target,model_version='RF v2 tuned (2005–2007 development, 2008 validation)'),ROOT/'model/us23_random_forest_v2.joblib',compress=3)
pd.DataFrame(rows).to_csv(ROOT/'RF_TUNING_RESULTS.csv',index=False)
report={'target':target,'development_years':[2005,2006,2007],'validation_year':2008,'development_n':len(train),'validation_n':len(valid),'validation_positives':int(yv.sum()),'selection_metric':'minimum Brier score','selected_candidate':best['candidate'],'selected_validation_metrics':best,'all_candidates':rows,'note':'Final artifact refit on all 2005–2008 training rows after validation. Reported 2008 scores apply to the development-fit candidate, not to final refit; independent future-year evaluation still required.'}
(ROOT/'RF_TUNING_REPORT.json').write_text(json.dumps(report,indent=2));print('SAVED',best,flush=True)
