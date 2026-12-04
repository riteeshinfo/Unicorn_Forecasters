"""Deterministic synthetic input smoke test; NOT real-world predictive accuracy."""
from services import load_model, score_company
import numpy as np,pandas as pd
rng=np.random.default_rng(2026);b=load_model();rows=[]
for i in range(35):
 sector=rng.choice(['software','web','cleantech','analytics','other'])
 funding=float(rng.choice([10000,100000,750000,3000000,10000000,30000000]))
 rounds=int(rng.integers(0,5));raised=float(rng.choice([0,100000,1000000,5000000,20000000]))
 raw={'id':f'new:test{i:03d}','sector':sector,'hub_density':float(rng.uniform(0,7)), 'is_hub':int(rng.integers(0,2)),'is_usa':int(rng.integers(0,2)),'location_known':1,'first_round_amt_log':float(np.log1p(funding)),'first_round_disclosed':1,'follow_on_rounds_12m':rounds,'follow_on_raised_12m_log':float(np.log1p(raised)),'has_pre_a_seed':int(rng.integers(0,2)),'early_investor_breadth':int(rng.integers(0,20)),'early_investors_disclosed':1,'founder_prior_exit_asof':int(rng.integers(0,2)),'founder_history_known':1,'age_at_first_funding_yrs':float(rng.uniform(0,12)),'founded_known':1}
 score=score_company(raw,b)['probability'];rows.append({'case':i+1,'sector':sector,'first_round_usd':funding,'follow_on_rounds':rounds,'follow_on_funding_usd':raised,'hub_density':raw['hub_density'],'investor_breadth':raw['early_investor_breadth'],'founder_prior_exit':raw['founder_prior_exit_asof'],'age_at_first_funding':raw['age_at_first_funding_yrs'],'rf_v2_exit_probability_pct':round(score*100,4)})
result=pd.DataFrame(rows);result.to_csv('RF_V2_RANDOM_INPUT_OUTPUTS.csv',index=False)
assert result.rf_v2_exit_probability_pct.nunique()>10
print('NEW INPUT TESTS',len(result),'unique',result.rf_v2_exit_probability_pct.nunique(),'min',result.rf_v2_exit_probability_pct.min(),'max',result.rf_v2_exit_probability_pct.max());print(result.head(5).to_string(index=False))
