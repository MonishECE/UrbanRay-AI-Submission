"""Reproducible synthetic-data training; disjoint dates and ray seeds for test."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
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
    model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1.,random_state=42).fit(X,y)
    rows=[]
    for day,hour,level,x,one,budget,truth,source,a,P,sky in test:
        hybrid,capped=predict_hybrid(model,x,one,area,budget)
        for method,p in [('no_reflection',source*(1-a)/area),('one_bounce_physics',one),('three_bounce_physics',shortwave_from_operator(source,P,sky,area,a,3)[0]),('learned_hybrid',hybrid)]:
            error=abs(p-truth);rows.append(dict(date=day,hour=hour,roof_albedo=level,method=method,mae_Wm2=float(error.mean()),wall_mae_Wm2=float(error[walls].mean()),area_weighted_mae_Wm2=float(np.average(error,weights=area)),guard_capped=bool(capped) if method=='learned_hybrid' else False))
    df=pd.DataFrame(rows);df.to_csv(OUT/'hybrid_holdout_SIMULATED.csv',index=False)
    means=df.groupby('method').mae_Wm2.mean().to_dict()
    # Never select the learned approximation over converged physics based only on this retrospective test.
    report=dict(evidence='hypothetical synthetic irradiation, same real-footprint geometry, distinct dates and operator seed; not real-world or geographic holdout',training_dates=[x[0] for x in TRAIN],test_dates=[x[0] for x in TEST],training_weather=TRAIN,test_weather=TEST,training_seed=711,test_seed=919,train_face_rows=len(y),test_scenarios=len(test),features=FEATURES,mean_scene_mae_Wm2=means,model_use='optional research comparator; default converged physics for interventions',geometry_sha256=sha,sklearn_version=sklearn.__version__)
    path=OUT/'hybrid_residual.joblib';joblib.dump({'model':model,'features':FEATURES,'sklearn_version':sklearn.__version__},path,compress=3)
    report['model_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();(OUT/'hybrid_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
