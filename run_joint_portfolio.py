"""Recompute simultaneous default portfolios across original 12 date/seed cases."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'src'))
from combined_portfolio import plans,DEFAULT
from integrated88 import load_verified_geometry
from urbanray import build_scene
from physics_plus import build_reciprocal_operator,solar_source_from_weather
from intervention import solve_transport,roof_cases

def main():
 raw=pd.read_csv(ROOT/'outputs/intervention_upgrade/roof_tradeoffs_SIMULATED.csv',dtype={'building_id':str});_,ps=plans(raw)
 rec,_=load_verified_geometry(ROOT/'data/nyc_88_source.geojson');scene=build_scene(rec,ground_cell_m=25,max_buildings=88);kind=scene['kind'];ids=scene['building_id'].astype(str);area=scene['area'];_,a=roof_cases(kind,ids);base=a[:,0];names=list(ps);albedos=[base];roofs=[]
 for name in names:
  aa=base.copy();mask=np.zeros(len(base),bool)
  for r in ps[name]['selected']:
   m=(kind=='roof')&(ids==r['building_id']);aa[m]=r['roof_albedo'];mask|=m
  albedos.append(aa);roofs.append(mask)
 samples=json.loads((ROOT/'data/archived_irradiance_12_samples.json').read_text());times=[pd.Timestamp(s['time_local']) for s in samples];dates=sorted(set(t.date().isoformat() for t in times));out=[]
 for seed in (202,303,404):
  P,sky,_=build_reciprocal_operator(scene,rays=32,seed=seed);sources=[]
  for j,(s,t) in enumerate(zip(samples,times)):
   src,_=solar_source_from_weather(scene,t.to_pydatetime(),s['dni_Wm2'],s['dhi_Wm2'],sky,shadow_samples=8,seed=seed+j);sources.append(src)
  for day in dates:
   src=np.mean([v for v,t in zip(sources,times) if t.date().isoformat()==day],axis=0);power,audit=solve_transport(P,src,np.stack(albedos,axis=1))
   for j,name in enumerate(names):
    delta=power[:,j+1]-power[:,0];wall=kind=='wall';out.append(dict(plan=name,seed=seed,date=day,roof_avoided_kw=float(-delta[roofs[j]].sum()/1000),wall_extra_kw=float(np.maximum(delta[wall],0).sum()/1000),peak_wall_extra_Wm2=float(np.max(np.maximum(delta[wall],0)/area[wall])),energy_residual=audit['max_relative_energy_residual']))
  print('joint seed',seed,flush=True)
 df=pd.DataFrame(out);folder=ROOT/'outputs/portfolio';folder.mkdir(exist_ok=True);df.to_csv(folder/'joint_default_SIMULATED.csv',index=False)
 for name,p in ps.items():
  s=df[df.plan==name];p.update(joint_mean_roof_kw=float(s.roof_avoided_kw.mean()),joint_min_roof_kw=float(s.roof_avoided_kw.min()),joint_mean_wall_kw=float(s.wall_extra_kw.mean()),joint_max_peak_wall_Wm2=float(s.peak_wall_extra_Wm2.max()))
 (folder/'joint_default.json').write_text(json.dumps(dict(status='Simulation only; same geometry and dates, not independent validation. Joint wall metric includes all walls. No global optimum claimed for interacting roofs.',config=DEFAULT,plans=ps),indent=2))
if __name__=='__main__':main()
