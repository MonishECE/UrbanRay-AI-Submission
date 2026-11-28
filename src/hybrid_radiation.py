"""Physics-first learned residual above one bounce, with conservative energy guard."""
import numpy as np

FEATURES=('source_Wm2','first_reflection_Wm2','one_bounce_abs_Wm2','albedo','sky','area_m2','height_m','normal_z','sun_up')

def components(P,source,area,albedo,sky,center,normal,sun):
    a=np.asarray(albedo,float);s=np.asarray(source,float);area=np.asarray(area,float)
    if (not np.isfinite(s).all() or not np.isfinite(a).all() or not np.isfinite(area).all()
        or (s<0).any() or (area<=0).any() or (a<0).any() or (a>=1).any()): raise ValueError('Invalid physical inputs')
    reflected=P.T@(a*s)
    absorbed=(1-a)*(s+reflected)
    # Power remaining after second emission, before escaping on that bounce.
    budget=float(np.dot(a*reflected,1-np.asarray(sky)))
    x=np.column_stack([s/area,reflected/area,absorbed/area,a,sky,area,center[:,2],normal[:,2],np.full(len(a),sun[2])])
    if not np.isfinite(x).all(): raise ValueError('Nonfinite features')
    return x,absorbed/area,max(0.,budget)

def predict_hybrid(model,x,one_bounce,area,budget):
    """Preserve exact one-bounce floor; cap learned extra absorption to remaining power."""
    x=np.asarray(x,float); floor=np.asarray(one_bounce,float);area=np.asarray(area,float)
    if (not np.isfinite(x).all() or not np.isfinite(floor).all() or not np.isfinite(area).all()
        or (floor<0).any() or (area<=0).any() or not np.isfinite(budget) or budget<0): raise ValueError('Invalid hybrid inputs')
    if budget<=1e-12:return floor.copy(),False
    raw=np.asarray(model.predict(x),float)
    if raw.shape!=floor.shape or not np.isfinite(raw).all():raise ValueError('Nonfinite model output')
    correction=np.maximum(0,raw);total=float(correction@area)
    scale=min(1.,budget/total) if total>0 else 1.
    return floor+correction*scale,scale<1.
