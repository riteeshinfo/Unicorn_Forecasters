from services import load_model, load_companies, score_company, INPUT_TRAITS
import numpy as np
b=load_model(); df=load_companies()
assert len(df)==6105 and df.id.is_unique
for _,row in df.head(5).iterrows():
    r=score_company(row.to_dict(),b)
    assert 0<=r['probability']<=1
    assert np.isclose(r['baseline']+r['features'].shap_value.sum(),r['probability'],atol=1e-7)
print('PASS: US23 Random Forest predictions and SHAP additivity on 5 real companies')
# new-startup pathway with all approved features from a representative record
new=df.iloc[0][['id']+INPUT_TRAITS].to_dict();new['id']='new:testcase'
r=score_company(new,b)
assert 0<=r['probability']<=1
print('PASS: new-startup model-ready input path')
