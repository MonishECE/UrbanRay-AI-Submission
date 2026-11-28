"""Retrospective model comparison on original synthetic split; no model files overwritten."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'src'))
from integrated88 import load_verified_geometry
from urbanray import build_scene
from physics_plus import build_reciprocal_operator,solar_source_from_weather,shortwave_from_operator
from intervention import solve_transport
from hybrid_radiation import components,predict_hybrid,FEATURES
OUT=ROOT/'outputs/intervention_upgrade'
# All inputs deliberately hypothetical, selected independently of old stress metrics.
TRAIN=[('2025-02-12',440,120),('2025-04-09',620,80),('2025-06-11',780,140),('2025-08-07',530,200),('2025-10-13',410,170),('2025-12-03',280,100)]
TEST=[('2025-01-17',380,90),('2025-05-14',730,120),('2025-09-04',490,240),('2025-11-19',350,160)]

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    records,sha=load_verified_geometry(ROOT/'data/nyc_88_source.geojson');scene=build_scene(records,ground_cell_m=25,max_buildings=88)
    area=scene['area'];kind=scene['kind'];walls=kind=='wall';base=np.select([kind=='roof',walls],[.18,.30],default=.12)
    train_x=[];train_y=[];test=[]
    for split,inputs,seed in [('train',TRAIN,711),('test',TEST,919)]:
        P,sky,_=build_reciprocal_operator(scene,rays=48,seed=seed)
        for day,dni,dhi in inputs:
            for hour in (10,14):
                t=pd.Timestamp(f'{day} {hour}:00',tz='America/New_York');source,sun=solar_source_from_weather(scene,t.to_pydatetime(),dni,dhi,sky,shadow_samples=12,seed=seed+hour)
                for level in (.18,.38,.58):
                    a=base.copy();a[kind=='roof']=level
                    truth=solve_transport(P,source,a)[0][:,0]/area
                    x,one,budget=components(P,source,area,a,sky,scene['center'],scene['normal'],sun)
                    if split=='train':train_x.append(x);train_y.append(np.maximum(0,truth-one))
                    else:test.append((day,hour,level,x,one,budget,truth,source,a,P,sky))
    X=np.vstack(train_x);y=np.concatenate(train_y)
    models={'ridge':make_pipeline(StandardScaler(),Ridge(alpha=1.0)), 'random_forest':RandomForestRegressor(n_estimators=40,max_depth=12,min_samples_leaf=8,random_state=42,n_jobs=2),'packaged_gradient_boosting':joblib.load(OUT/'hybrid_residual.joblib')['model']}
    rows=[]
    for name,m in models.items():
        if name!='packaged_gradient_boosting':m.fit(X,y)
        for day,hour,level,x,one,budget,truth,source,a,P,sky in test:
            p,capped=predict_hybrid(m,x,one,area,budget);err=np.abs(p-truth)
            rows.append(dict(model=name,date=day,hour=hour,roof_albedo=level,mae_Wm2=float(err.mean()),wall_mae_Wm2=float(err[walls].mean()),guard_capped=bool(capped)))
        print('evaluated',name,flush=True)
    df=pd.DataFrame(rows);dest=ROOT/'outputs/rubric_evidence';dest.mkdir(exist_ok=True)
    df.to_csv(dest/'ai_model_comparison_SIMULATED.csv',index=False)
    means=df.groupby('model')[['mae_Wm2','wall_mae_Wm2']].mean().to_dict('index')
    report=dict(scope='Retrospective comparison on original held-out synthetic dates and ray seed; same geometry; not independent field validation or fresh blind selection',training_rows=len(y),test_scenarios=len(test),training_dates=TRAIN,test_dates=TEST,training_seed=711,test_seed=919,features=FEATURES,models={'ridge':'StandardScaler + Ridge(alpha=1)','random_forest':'40 trees, depth 12, min leaf 8, seed 42','packaged_gradient_boosting':'Existing model, not retrained'},mean_errors=means,sklearn_version=sklearn.__version__)
    (dest/'ai_model_comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
