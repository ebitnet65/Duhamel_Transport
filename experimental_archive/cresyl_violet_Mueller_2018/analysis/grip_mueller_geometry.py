"""Profile response geometry of fixed-variance Mueller benchmark.
A profile is a synthetic response distance, not a confidence interval."""
import json
import numpy as np
from scipy.optimize import least_squares
from grip_mueller import Model, X0, OUT, CHANNELS

def analyze():
    data=np.load(OUT/'grip_mueller.npz')
    r=json.loads((OUT/'grip_mueller.json').read_text())
    m=Model(.75)
    keys=['2Q','1Q2Q','joint']
    groups=[[keys[0]],[keys[1]],list(CHANNELS)]
    out={'metric_analysis':{},'profile':{}}
    for k,chs in zip(keys,groups):
        G=data['G_active_'+k]
        ev,v=np.linalg.eigh(G)
        scales=np.sqrt(np.diag(G))
        prof=G[0,0]-G[0,1:]@np.linalg.solve(G[1:,1:],G[1:,0])
        # unconstrained conditional slope of other coordinates when q changes
        slope=-np.linalg.solve(G[1:,1:],G[1:,0])
        # at the boundary r_ef=1, only r_e'f' is free for conditional slope
        boundary_prof=G[0,0]-G[0,2]**2/G[2,2]
        x=np.array(r['fits'][k]['methods']['nonlinear_grip']['x'])
        residual,J=m.evaluate(x,chs)
        gp=J.T@J
        grad=J.T@residual
        # metric and residual curvature separable for fixed q on face ef=1
        tangent=gp[np.ix_([0,2],[0,2])]
        out['metric_analysis'][k]={'G':G.tolist(),'eigenvalues':ev.tolist(),'eigenvectors_columns':v.tolist(),
            'condition_number':float(ev[-1]/ev[0]),'column_norms':scales.tolist(),
            'column_cosines':(G/(scales[:,None]*scales[None,:])).tolist(),
            'profiled_q_G':float(prof),'profiled_q_G_face':float(boundary_prof),
            'unconstrained_compensation_slopes':slope.tolist(),'optimum_G':gp.tolist(),
            'optimum_gradient_half_squared':grad.tolist(),'optimum_face_eigenvalues':np.linalg.eigvalsh(tangent).tolist()}
    # Coarse 21-point scan plus exact fitted minimizers from each objective.
    # Full nonlinear bounded 2-parameter optimization at each fixed q.
    qgrid=np.unique(np.r_[np.linspace(-1,1,21),[r['fits'][k]['methods']['nonlinear_grip']['x'][0] for k in keys]])
    # Optimize ef & e'f' jointly; analytic Jacobian includes both.
    for k,chs in zip(keys,groups):
        prev=np.array(r['fits'][k]['methods']['nonlinear_grip']['x'][1:])
        rows=[]
        for q in qgrid:
            x=lambda b:np.r_[q,b]
            sol=least_squares(lambda b:m.evaluate(x(b),chs)[0],np.clip(prev,-1+1e-9,1-1e-9),
                              jac=lambda b:m.evaluate(x(b),chs)[1][:,1:],bounds=(-1,1),
                              ftol=1e-10,xtol=1e-10,gtol=1e-11,max_nfev=40)
            prev=sol.x
            rows.append({'q':float(q),'r_ef':float(sol.x[0]),'r_epfp':float(sol.x[1]),'error':float(np.sqrt(2*sol.cost)),
                         'optimality':float(sol.optimality),'success':bool(sol.success)})
        out['profile'][k]=rows
        print(k, 'range percent',100*min(x['error'] for x in rows),100*max(x['error'] for x in rows),'ef range',min(x['r_ef'] for x in rows),max(x['r_ef'] for x in rows),flush=True)
        (OUT/'grip_mueller_geometry.json').write_text(json.dumps(out,indent=2)+'\n')
    print('done',m.count,flush=True)
if __name__=='__main__':analyze()
