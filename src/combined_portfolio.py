"""Budgeted screening from isolated roof simulations, not measured savings."""
import numpy as np
from portfolio_optimizer import annuity_factor,value_per_kwh_heat
DEFAULT=dict(budget_usd=500000,fixed_cost_per_building_usd=4500,cost_per_m2_usd=16,high_albedo_cost_multiplier=1.15,equivalent_sun_hours_year=1000,heat_to_load_fraction=.20,electricity_price_usd_per_kwh=.22,hvac_cop=3.5,program_years=20,discount_rate=.06,risk_aversion=.25,facade_penalty_usd_per_kw=0,max_peak_wall_extra_Wm2=1000)
GRID=500

def table(raw,cfg):
 c={**DEFAULT,**cfg};d=raw.copy().sort_values(['building_id','roof_albedo']).reset_index(drop=True)
 if any(not np.isfinite(v) or v<0 for v in c.values()) or c['risk_aversion']>1 or c['high_albedo_cost_multiplier']<1 or c['budget_usd']>10000000:raise ValueError('invalid scenario')
 if d.duplicated(['building_id','roof_albedo']).any():raise ValueError('duplicate alternatives')
 cols=['roof_albedo','roof_area_m2','mean_roof_avoided_kW','min_roof_avoided_kW','mean_other_wall_extra_kW','max_other_wall_extra_kW','max_peak_wall_extra_Wm2']
 if not np.isfinite(d[cols].to_numpy()).all() or (d[cols]<0).any().any() or not d.roof_albedo.isin([.38,.58]).all() or (d.roof_area_m2<=0).any():raise ValueError('invalid physical data')
 d['cost']=c['fixed_cost_per_building_usd']+d.roof_area_m2*c['cost_per_m2_usd']*np.where(d.roof_albedo>.4,c['high_albedo_cost_multiplier'],1)
 if (d.cost<=0).any():raise ValueError('nonpositive cost')
 r=c['risk_aversion'];d['screen_kw']=(1-r)*d.mean_roof_avoided_kW+r*d.min_roof_avoided_kW
 d['annual_value']=d.screen_kw*c['equivalent_sun_hours_year']*value_per_kwh_heat(c)
 d['npv']=d.annual_value*annuity_factor(c['program_years'],c['discount_rate'])-d.cost
 d['score']=d.npv-c['facade_penalty_usd_per_kw']*d.max_other_wall_extra_kW
 d['eligible']=d.max_peak_wall_extra_Wm2<=c['max_peak_wall_extra_Wm2'];return d

def optimize(d,budget,grid=GRID):
 """Exact multiple-choice knapsack on conservative cost grid; one option per building."""
 if not np.isfinite(budget) or budget<0 or budget>10000000 or grid<=0:raise ValueError('invalid budget/grid')
 cap=int(budget//grid);dp=np.zeros(cap+1);history=[]
 for _,g in d.groupby('building_id',sort=False):
  old=dp.copy();pick=np.full(cap+1,-1,dtype=int)
  for i,r in g.iterrows():
   w=int(np.ceil(r.cost/grid))
   if not r.eligible or r.score<=0 or w>cap:continue
   vals=old[:cap+1-w]+r.score;idx=np.flatnonzero(vals>dp[w:])+w;dp[idx]=vals[idx-w];pick[idx]=i
  history.append(pick)
 chosen=[];k=cap
 for pick in reversed(history):
  i=pick[k]
  if i>=0:chosen.append(int(i));k-=int(np.ceil(d.loc[i,'cost']/grid))
 return sorted(chosen)

def greedy(d,budget,metric):
 x=d.copy();x['metric']=x.score/x.cost if metric=='value_per_dollar' else x[metric];chosen=[];used=set();cost=0
 for i,r in x.sort_values(['metric','score'],ascending=False,kind='stable').iterrows():
  if r.eligible and r.score>0 and r.building_id not in used and cost+r.cost<=budget+1e-9:chosen.append(int(i));used.add(r.building_id);cost+=r.cost
 return sorted(chosen)

def summarize(d,ids):
 s=d.loc[ids];cost=float(s.cost.sum());annual=float(s.annual_value.sum())
 return dict(selected=[dict(building_id=str(r.building_id),roof_albedo=float(r.roof_albedo)) for r in s.itertuples()],cost_usd=cost,annual_value_usd=annual,npv_usd=float(s.npv.sum()),objective=float(s.score.sum()),payback_years=cost/annual if annual>0 else None,mean_isolated_roof_kw=float(s.mean_roof_avoided_kW.sum()),sum_isolated_wall_kw=float(s.mean_other_wall_extra_kW.sum()))

def plans(raw,cfg=None):
 c={**DEFAULT,**(cfg or {})};d=table(raw,c);b=c['budget_usd'];ix={'optimizer':optimize(d,b),**{k:greedy(d,b,k) for k in ['roof_area_m2','mean_roof_avoided_kW','value_per_dollar']}};return d,{k:summarize(d,v) for k,v in ix.items()}
