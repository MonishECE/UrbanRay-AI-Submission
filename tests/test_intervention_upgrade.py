from pathlib import Path
import sys,json
import numpy as np,pandas as pd,pytest
from scipy.sparse import csr_matrix
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from intervention import solve_transport,roof_cases,pareto_mask
from hybrid_radiation import predict_hybrid,components

def test_transport_analytical_two_patch():
    P=csr_matrix([[0,.5],[.5,0]])
    a=np.array([.2,.4]);s=np.array([100.,20.]);p,meta=solve_transport(P,s,a)
    expected=(1-a)*np.linalg.solve(np.eye(2)-P.T.toarray()@np.diag(a),s)
    assert np.allclose(p[:,0],expected);assert meta['max_relative_energy_residual']<1e-9

def test_transport_batch_matches_individual():
    P=csr_matrix([[0,.3],[.1,0]]);s=np.array([100.,15.]);a=np.array([[.2,.6],[.3,.3]])
    p,_=solve_transport(P,s,a)
    for j in range(2):assert np.allclose(p[:,j],solve_transport(P,s,a[:,j])[0][:,0])

@pytest.mark.parametrize('P,s,a',[([[0,1.1],[0,0]],[1,2],[.2,.3]),([[0,0],[0,0]],[1,float('nan')],[.2,.3]),([[0,0],[0,0]],[1,2],[.2,1])])
def test_transport_invalid(P,s,a):
    with pytest.raises(ValueError):solve_transport(P,s,a)

def test_isolated_roof_only_and_zero_transfer():
    kind=['roof','wall','roof'];ids=['a','a','b'];cases,a=roof_cases(kind,ids)
    assert cases==[('a',.38),('a',.58),('b',.38),('b',.58)]
    assert np.count_nonzero(a[:,2]!=a[:,0])==1
    p,_=solve_transport(csr_matrix((3,3)),np.array([100.,20.,50.]),a)
    assert p[0,0]-p[0,2]==pytest.approx(40);assert np.allclose(p[1,:],p[1,0])

def test_pareto():
    assert pareto_mask([1,2,3,3],[1,1,2,2]).tolist()==[False,True,True,True]

class Huge:
    def predict(self,x):return np.full(len(x),1000.)

def test_hybrid_guard_preserves_floor_and_budget():
    floor=np.array([2.,4.]);area=np.array([2.,3.]);p,cap=predict_hybrid(Huge(),np.zeros((2,9)),floor,area,5.)
    assert cap and np.all(p>=floor) and (p-floor)@area==pytest.approx(5.)
    assert np.array_equal(predict_hybrid(Huge(),np.zeros((2,9)),floor,area,0.)[0],floor)

def test_packaged_new_evidence():
    out=ROOT/'outputs/intervention_upgrade';r=json.loads((out/'report.json').read_text());h=json.loads((out/'hybrid_report.json').read_text());df=pd.read_csv(out/'individual_roof_sensitivity_SIMULATED.csv');s=pd.read_csv(out/'roof_tradeoffs_SIMULATED.csv');bench=pd.read_csv(out/'hybrid_holdout_SIMULATED.csv')
    assert len(df)==2112 and len(s)==176 and r['max_energy_residual']<1e-8
    assert not df.duplicated(['building_id','roof_albedo','seed','date']).any()
    assert np.allclose(df.groupby(['building_id','roof_albedo']).size(),12)
    assert set(h['training_dates']).isdisjoint(h['test_dates']) and h['training_seed']!=h['test_seed']
    for k,v in h['mean_scene_mae_Wm2'].items():assert bench[bench.method==k].mae_Wm2.mean()==pytest.approx(v)
    assert h['mean_scene_mae_Wm2']['learned_hybrid']<h['mean_scene_mae_Wm2']['one_bounce_physics']
    assert h['mean_scene_mae_Wm2']['three_bounce_physics']<h['mean_scene_mae_Wm2']['learned_hybrid']
    assert (out/'Retrofit_Explorer_OFFLINE.html').is_file()
