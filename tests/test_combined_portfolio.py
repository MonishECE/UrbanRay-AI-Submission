import sys,json,itertools
from pathlib import Path
import pandas as pd, numpy as np, pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from combined_portfolio import optimize,plans,DEFAULT,table

def test_multiple_choice_matches_exhaustive():
 d=pd.DataFrame(dict(building_id=['a','a','b','b','c'],cost=[500,1000,500,1000,500],score=[3,8,4,7,2],eligible=[True]*5))
 ix=optimize(d,1500);best=max(sum(d.loc[i,'score'] for i in t if i>=0) for t in itertools.product([-1,0,1],[-1,2,3],[-1,4]) if sum(d.loc[i,'cost'] for i in t if i>=0)<=1500)
 assert d.loc[ix,'score'].sum()==best and not d.loc[ix,'building_id'].duplicated().any()

def test_real_screening_and_zero_budget():
 raw=pd.read_csv(ROOT/'outputs/intervention_upgrade/roof_tradeoffs_SIMULATED.csv',dtype={'building_id':str});_,ps=plans(raw)
 assert ps['optimizer']['selected']
 for p in ps.values():
  assert p['cost_usd']<=DEFAULT['budget_usd'];assert len({r['building_id'] for r in p['selected']})==len(p['selected'])
 _,p=plans(raw,{'budget_usd':0});assert all(not x['selected'] for x in p.values())

def test_joint_packaged():
 out=ROOT/'outputs/portfolio';j=json.loads((out/'joint_default.json').read_text());s=json.loads((out/'screening_default.json').read_text());df=pd.read_csv(out/'joint_default_SIMULATED.csv')
 assert j['config']==s['config']==DEFAULT and len(df)==48 and df.energy_residual.max()<1e-8
 for k,p in j['plans'].items():
  assert p['selected']==s['plans'][k]['selected'];assert p['joint_mean_roof_kw']==pytest.approx(df[df.plan==k].roof_avoided_kw.mean())
 assert (out/'Decision_Studio_OFFLINE.html').is_file()

def test_low_value_can_select_nothing():
 raw=pd.read_csv(ROOT/'outputs/intervention_upgrade/roof_tradeoffs_SIMULATED.csv',dtype={'building_id':str});_,ps=plans(raw,{'equivalent_sun_hours_year':720,'heat_to_load_fraction':.10});assert not ps['optimizer']['selected']
