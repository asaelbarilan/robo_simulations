"""Constrained Euclidean projection with a quadratic Lagrangian certificate."""


import numpy as np
from scipy.optimize import minimize, nnls


def _solve(raw, position, step=.2, low=(-1.5,-1.), high=(1.5,1.), repair_feasibility=False):
    raw=np.asarray(raw); position=np.asarray(position)
    if raw.ndim!=2 or raw.shape[1]!=2 or len(raw)<2 or position.shape!=(2,):
        raise ValueError('Expected a two-dimensional path and fixed start')
    if not np.isfinite(raw).all() or not np.isfinite(position).all() or step<=0:
        raise ValueError('Finite coordinates and positive step required')
    n=len(raw)-1; target=raw[1:].ravel()
    lo=np.tile(low,n); hi=np.tile(high,n)
    edges=[]
    for k in range(n):
        e=np.zeros((2,2*n)); e[:,2*k:2*k+2]=np.eye(2)
        if k: e[:,2*k-2:2*k]=-np.eye(2)
        edges.append(e)
    offsets=[position if k==0 else np.zeros(2) for k in range(n)]
    def constraints(y):
        return np.r_[[step**2-np.square(e@y-o).sum() for e,o in zip(edges,offsets)],y-lo,hi-y]
    def jac(y):
        return np.vstack([-2*(e@y-o)@e for e,o in zip(edges,offsets)]+[np.eye(2*n),-np.eye(2*n)])
    def objective(y): return .5*np.square(y-target).sum()
    result=minimize(objective,np.tile(position,n),jac=lambda y:y-target,
        method='SLSQP',constraints=[dict(type='ineq',fun=constraints,jac=jac)],
        options=dict(ftol=1e-13,maxiter=2000))
    # BEGIN FEASIBILITY REPAIR
    if repair_feasibility:
        # Box projection is nonexpansive. Uniform contraction toward the fixed
        # start then enforces every edge bound while retaining box feasibility.
        # Recompute the full certificate below; do not relax either tolerance.
        y=np.clip(result.x,lo,hi)
        trial=np.vstack([position,y.reshape(n,2)])
        longest=float(np.linalg.norm(np.diff(trial,axis=0),axis=1).max())
        if longest>step:
            scale=(step/longest)*(1-8*np.finfo(float).eps)
            y=(position+scale*(y.reshape(n,2)-position)).ravel()
        result.x=y
    # END FEASIBILITY REPAIR
    y=result.x; g=constraints(y); j=jac(y)
    active=np.flatnonzero(g<=1e-7)
    lam=np.zeros(len(g))
    if len(active):lam[active]=nnls(j[active].T,y-target,maxiter=10000)[0]
    residual=y-target-j.T@lam
    h=np.eye(2*n)
    for k,e in enumerate(edges):h+=2*lam[k]*(e.T@e)
    # Lagrangian is a quadratic with positive definite Hessian. Its unconstrained
    # minimum is a dual lower bound because every multiplier is nonnegative.
    dual=objective(y)-lam@g-.5*residual@np.linalg.solve(h,residual)
    gap=objective(y)-dual
    feasible=float(-min(0.,g.min()))
    projected=np.vstack([position,y.reshape(n,2)])
    physical=max(0.,float(np.max(np.linalg.norm(np.diff(projected,axis=0),axis=1)-step)),
        float(np.max(np.asarray(low)-projected)),float(np.max(projected-np.asarray(high))))
    if not np.isfinite(y).all() or feasible>1e-10 or physical>1e-10:
        raise RuntimeError(f'Projection infeasible: {result.message}; violation={physical}')
    if not np.isfinite(gap) or abs(gap)>1e-10*max(1.,objective(y)):
        raise RuntimeError(f'Projection optimality certificate failed: gap={gap}')
    return projected,dict(success=bool(result.success),
        objective=objective(y),dual_bound=dual,gap=gap,violation=feasible,iterations=result.nit)

# COMPATIBILITY WRAPPER
def project_with_certificate(raw, position, step=.2, low=(-1.5,-1.), high=(1.5,1.)):
    try:
        return _solve(raw,position,step,low,high)
    except RuntimeError as error:
        if not str(error).startswith('Projection infeasible:'):
            raise
        result, certificate=_solve(raw,position,step,low,high,repair_feasibility=True)
        certificate.update(feasibility_repaired=True,original_failure=str(error))
        return result, certificate



