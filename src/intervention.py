"""Energy-conserving diffuse shortwave counterfactuals, not field forecasts."""
import numpy as np
from scipy.sparse import csr_matrix


def solve_transport(P, source, albedo, *, rtol=1e-10, max_iter=200):
    """Batched patch powers (W). Each column is an independent intervention.

    Iterates incoming = source + P.T @ (albedo * incoming) to convergence.
    No residual is silently discarded; checks total absorbed and escaped energy.
    """
    P=csr_matrix(P,dtype=float)
    src=np.asarray(source,float); a=np.asarray(albedo,float)
    if src.ndim==1: src=src[:,None]
    if a.ndim==1: a=a[:,None]
    n=P.shape[0]
    if P.shape!=(n,n) or src.ndim!=2 or a.ndim!=2 or src.shape[0]!=n or a.shape[0]!=n:
        raise ValueError('Incompatible transport dimensions')
    src,a=np.broadcast_arrays(src,a)
    rows=np.asarray(P.sum(axis=1)).ravel()
    if (not np.isfinite(P.data).all() or (P.data<0).any() or (rows>1+1e-10).any()
        or not np.isfinite(src).all() or (src<0).any() or not np.isfinite(a).all()
        or (a<0).any() or (a>=1).any() or not 0<rtol<1 or max_iter<1):
        raise ValueError('Invalid transport inputs')
    incoming=src.copy(); scale=np.maximum(1,src.sum(axis=0))
    for iteration in range(1,max_iter+1):
        new=src+P.T@(a*incoming)
        residual=np.abs(new-incoming).sum(axis=0)/scale
        incoming=new
        if np.max(residual)<=rtol: break
    else: raise RuntimeError('Shortwave transport did not converge')
    absorbed=(1-a)*incoming
    escaped=np.maximum(0,1-rows)@(a*incoming)
    closure=np.abs(src.sum(axis=0)-absorbed.sum(axis=0)-escaped)/scale
    if np.max(closure)>max(1e-8,rtol*10): raise RuntimeError('Energy closure failed')
    return absorbed, {'iterations':iteration,'max_relative_energy_residual':float(np.max(closure))}


def roof_cases(kind, ids, levels=(.38,.58)):
    kind=np.asarray(kind); ids=np.asarray(ids).astype(str)
    if kind.shape!=ids.shape or kind.ndim!=1 or not np.isin(kind,['roof','wall','ground']).all():
        raise ValueError('Invalid scene annotations')
    if not levels or any(not .18<x<1 for x in levels) or len(set(levels))!=len(levels):
        raise ValueError('Invalid distinct retrofit albedos')
    base=np.select([kind=='roof',kind=='wall'],[.18,.30],default=.12)
    cases=[(bid,float(level)) for bid in sorted(set(ids[kind=='roof'])) for level in levels]
    albedo=np.repeat(base[:,None],len(cases)+1,axis=1)
    for j,(bid,level) in enumerate(cases,1): albedo[(kind=='roof')&(ids==bid),j]=level
    return cases,albedo


def pareto_mask(benefit, harm):
    """Nondominated points: maximize benefit and minimize harm; ties retained."""
    b=np.asarray(benefit,float); h=np.asarray(harm,float)
    if b.ndim!=1 or b.shape!=h.shape or not np.isfinite(b).all() or not np.isfinite(h).all():
        raise ValueError('Invalid objective arrays')
    return ~np.any((b[None,:]>=b[:,None])&(h[None,:]<=h[:,None])&
                   ((b[None,:]>b[:,None])|(h[None,:]<h[:,None])),axis=1)
