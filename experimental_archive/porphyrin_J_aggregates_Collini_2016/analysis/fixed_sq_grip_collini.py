"""Sensitivity to treating the reported SQ coherence rate as fixed."""
import json
import numpy as np
from scipy.optimize import minimize
from grip_collini import OUT,X0,cov,coords,det,detjac,CHANNELS
from reproduce_collini import K0,psd_repair,Model,spectrum,C
def main():
    r=json.loads((OUT/'grip_collini.json').read_text())
    for ch in ['NR','DQC']:
        if ch not in r['fits']:r['fits'][ch]=json.loads((OUT/('part_'+ch+'.json')).read_text())
    G=sum(np.array(r['fits'][ch]['metric']) for ch in CHANNELS)/3
    x=lambda u:np.r_[X0[0],u]
    sol=minimize(lambda u:50*(x(u)-X0)@G@(x(u)-X0),coords(psd_repair(K0))[1:],
        jac=lambda u:100*(G@(x(u)-X0))[1:],method='SLSQP',bounds=[(-1,1)]*2,
        constraints=[{'type':'ineq','fun':lambda u:det(x(u)),'jac':lambda u:detjac(x(u))[1:]}],
        options={'ftol':1e-12,'maxiter':100})
    assert sol.success and det(x(sol.x))>-1e-8
    m=Model(cov(x(sol.x)),3);arch=np.load(OUT.parent/'reproduction_finite/spectra.npz')
    # earlier finite run exactly matches coarse grid (see settings)
    sigma=2*np.sqrt(np.log(2))/(C*450)
    f3=arch['omega3'];f1={'R':arch['omega1'],'NR':arch['omega1'],'DQC':arch['omega2']}
    errors={}
    for ch in CHANNELS:
        end=150 if ch=='DQC' else 75;scan=np.linspace(0,end,round(end/3)+1)
        z=spectrum(m,ch,scan,f1[ch],f3,1.5,sigma,True);ref=arch['reported_'+ch]
        errors[ch]=float(np.linalg.norm(z-ref)/np.linalg.norm(ref))
    obj=float(np.sqrt(np.mean(np.array(list(errors.values()))**2)))
    d={'x':x(sol.x).tolist(),'covariance':cov(x(sol.x)).tolist(),'eigenvalues':np.linalg.eigvalsh(cov(x(sol.x))).tolist(),'errors':errors,'joint':obj,'linear_predicted':float(np.sqrt(2*sol.fun/100))}
    (OUT/'grip_collini_fixed_sq_local.json').write_text(json.dumps(d,indent=2)+'\n');print(d,flush=True)
if __name__=='__main__':main()
