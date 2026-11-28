"""Rebuild the individual-roof screening and fixed-model stress benchmark."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from integrated88 import load_verified_geometry
from urbanray import build_scene
from physics_plus import build_reciprocal_operator,solar_source_from_weather,shortwave_from_operator
from intervention import solve_transport,roof_cases,pareto_mask
from decision_engine import UrbanRayDecisionEngine
from geometry_features import build_geometry_graph

OUT=ROOT/'outputs/intervention_upgrade'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    records,sha=load_verified_geometry(ROOT/'data/nyc_88_source.geojson')
    scene=build_scene(records,ground_cell_m=25,max_buildings=88)
    kind=scene['kind'];ids=scene['building_id'].astype(str); area=scene['area']
    cases,alpha=roof_cases(kind,ids); walls=kind=='wall'
    raw=ROOT/'data/archived_irradiance_12_samples.json'; samples=json.loads(raw.read_text())
    times=[pd.Timestamp(s['time_local']) for s in samples]; dates=sorted(set(t.date().isoformat() for t in times))
    results=[]; audits=[]; source_sets=[]
    # Independent operator seeds, same sample weather; no confidence-interval claim.
    for seed in (202,303,404):
        P,sky,op=build_reciprocal_operator(scene,rays=32,seed=seed)
        sources=[]
        for j,(s,t) in enumerate(zip(samples,times)):
            src,sun=solar_source_from_weather(scene,t.to_pydatetime(),s['dni_Wm2'],s['dhi_Wm2'],sky,shadow_samples=8,seed=seed+j)
            sources.append(src)
        for day in dates:
            selected=[v for v,t in zip(sources,times) if t.date().isoformat()==day]
            # Linearity makes the mean-of-snapshots solution exact for fixed albedos.
            source=np.mean(selected,axis=0)
            power,audit=solve_transport(P,source,alpha)
            audits.append({'date':day,'seed':seed,**audit})
            base=power[:,0]
            for j,(bid,level) in enumerate(cases,1):
                roof=(kind=='roof')&(ids==bid); other=walls&(ids!=bid)
                delta=power[:,j]-base
                gain=float(-delta[roof].sum()/1000)
                harm=float(np.maximum(delta[other],0).sum()/1000)
                peak=float(np.max(np.maximum(delta[other],0)/area[other]))
                simple=float(np.sum(source[roof]*(level-.18))/1000)
                results.append(dict(building_id=bid,roof_albedo=level,seed=seed,date=day,roof_area_m2=float(area[roof].sum()),roof_avoided_kW=gain,other_wall_extra_kW=harm,peak_other_wall_extra_Wm2=peak,direct_only_roof_avoided_kW=simple))
        print('Completed transport seed',seed,flush=True)
        if seed==202: source_sets=[P,sky]
    df=pd.DataFrame(results);df.to_csv(OUT/'individual_roof_sensitivity_SIMULATED.csv',index=False)
    summary=df.groupby(['building_id','roof_albedo'],as_index=False).agg(roof_area_m2=('roof_area_m2','first'),mean_roof_avoided_kW=('roof_avoided_kW','mean'),min_roof_avoided_kW=('roof_avoided_kW','min'),max_roof_avoided_kW=('roof_avoided_kW','max'),mean_other_wall_extra_kW=('other_wall_extra_kW','mean'),max_other_wall_extra_kW=('other_wall_extra_kW','max'),max_peak_wall_extra_Wm2=('peak_other_wall_extra_Wm2','max'),mean_direct_only_roof_avoided_kW=('direct_only_roof_avoided_kW','mean'))
    summary['robust_pareto']=pareto_mask(summary.min_roof_avoided_kW,summary.max_other_wall_extra_kW)
    summary=summary.sort_values(['mean_roof_avoided_kW','building_id'],ascending=[False,True]);summary.to_csv(OUT/'roof_tradeoffs_SIMULATED.csv',index=False)
    # Frozen-model stress test: explicitly hypothetical weather, NOT a new field holdout.
    P,sky=source_sets; graph=build_geometry_graph(scene)
    engine=UrbanRayDecisionEngine.from_paths(ROOT/'outputs/geometry_ai_upgrade/regression_surrogate.joblib',ROOT/'outputs/geometry_ai_upgrade/hotspot_surrogate.joblib')
    scenarios=[('2025-03-20T12:00:00-04:00',650,100,12,4),('2025-09-22T15:00:00-04:00',550,170,24,3),('2025-12-21T12:00:00-05:00',500,80,5,5),('2025-07-10T10:00:00-04:00',150,300,29,2),('2025-07-10T16:00:00-04:00',850,100,34,3),('2025-07-10T00:00:00-04:00',0,0,24,2)]
    rows=[]
    for t,dni,dhi,temp,wind in scenarios:
        src,sun=solar_source_from_weather(scene,pd.Timestamp(t).to_pydatetime(),dni,dhi,sky,shadow_samples=8,seed=880)
        weather=dict(direct_normal_irradiance_instant=dni,diffuse_radiation_instant=dhi,temperature_2m=temp,wind_speed_10m=wind)
        for level in (.18,.58):
            a=alpha[:,0].copy();a[kind=='roof']=level
            truth=solve_transport(P,src,a)[0][:,0]/area
            result=engine.predict_scene(scene,src,sky,sun,weather,a,geometry_graph=graph)
            for name,pred in [('no_reflection',src*(1-a)/area),('one_bounce_physics',shortwave_from_operator(src,P,sky,area,a,1)[0]),('three_bounce_physics',shortwave_from_operator(src,P,sky,area,a,3)[0]),('frozen_radiation_ai',result.radiation.flux_Wm2),('frozen_hotspot_ai',result.hotspots.flux_Wm2)]:
                e=pred-truth; rows.append(dict(time=t,roof_albedo=level,method=name,mae_Wm2=float(np.mean(abs(e))),wall_mae_Wm2=float(np.mean(abs(e[walls]))),area_weighted_mae_Wm2=float(np.average(abs(e),weights=area)),rmse_Wm2=float(np.sqrt(np.mean(e**2)))))
        print('Stress benchmark',t,flush=True)
    stress=pd.DataFrame(rows);stress.to_csv(OUT/'frozen_ai_stress_SIMULATED.csv',index=False)
    stats=stress[stress.time!=scenarios[-1][0]].groupby('method').mae_Wm2.mean().to_dict()
    report={'status':'simulation only; no measured intervention or field validation','geometry_sha256':sha,'irradiance_archive_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'geometry_patches':len(area),'buildings':len(records),'candidate_count':len(cases),'irradiance_samples':len(samples),'dates':dates,'operator_seeds':[202,303,404],'rays_per_patch':32,'shadow_samples':8,'case_evaluations':len(df),'max_energy_residual':max(a['max_relative_energy_residual'] for a in audits),'robust_pareto_count':int(summary.robust_pareto.sum()),'stress_mean_daylight_mae_Wm2':stats,'stress_weather':'hypothetical inputs; frozen weights, converged simulation reference; same geometry, not independent field or geographic holdout','stress_inputs':[dict(time=t,dni_Wm2=dni,dhi_Wm2=dhi,temperature_C=temp,wind_ms=wind) for t,dni,dhi,temp,wind in scenarios],'model_sha256':{name:hashlib.sha256((ROOT/'outputs/geometry_ai_upgrade'/name).read_bytes()).hexdigest() for name in ['regression_surrogate.joblib','hotspot_surrogate.joblib']},'transport_audits':audits,'interpretation':'kW is mean instantaneous modeled absorbed solar power across three archived daylight samples per date, not kWh/day; min/max across dates/seeds are sensitivity ranges, not confidence intervals. Candidate effects are isolated in this approximate model only. Pareto is two-objective, not a safety standard or cost optimization.'}
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('transport_audits','stress_inputs')},indent=2),flush=True)
if __name__=='__main__':main()
