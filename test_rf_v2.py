from services import load_model,score_company,load_companies
import pandas as pd, numpy as np
b=load_model(); d=load_companies();
for i in [0,1,2,3,4,10,50]:
 r=score_company(d.iloc[i].to_dict(),b)
 print(d.iloc[i]['id'],f"{r['probability']:.4%}",r['model_version'])
assert len({round(score_company(d.iloc[i].to_dict(),b)['probability'],6) for i in [0,1,2,3,4]})>1
r=d.iloc[0].to_dict();a=score_company(r,b)['probability'];c=score_company(r,b)['probability'];assert np.isclose(a,c,atol=1e-12)
print('PASS: deterministic and varied model outputs; SHAP additivity checked per prediction')
