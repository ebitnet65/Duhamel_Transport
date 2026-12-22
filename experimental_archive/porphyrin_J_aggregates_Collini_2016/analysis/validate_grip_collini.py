"""Refined (n=4, dt=1 fs, scan ~2 fs) evaluation of GRIP candidates.
Re-evaluate the original refined forward model, not a new fit."""
import json
import numpy as np
from grip_collini import OUT, CHANNELS, cov
from reproduce_collini import Model, K0, C, spectrum
def main():
    rr=json.loads((OUT/'grip_collini.json').read_text())
    part=OUT/'part_joint.json'
    joint=json.loads(part.read_text()) if part.exists() else rr['fits']['joint']
    arch=np.load(OUT.parent/'reproduction_finite_refined/spectra.npz')
    f3=arch['omega3'];f1={'R':arch['omega1'],'NR':arch['omega1'],'DQC':arch['omega2']}
    sigma=2*np.sqrt(np.log(2))/(C*450); report={}
    for method in ['frobenius','local_grip','nonlinear_grip']:
        x=np.array(joint['methods'][method]['x']);m=Model(cov(x),4);errors={}
        for ch in CHANNELS:
            end=150 if ch=='DQC' else 75;scan=np.linspace(0,end,round(end/2)+1)
            z=spectrum(m,ch,scan,f1[ch],f3,1.,sigma,True);ref=arch['reported_'+ch]
            errors[ch]=float(np.linalg.norm(z-ref)/np.linalg.norm(ref))
        report[method]={'errors':errors,'joint':float(np.sqrt(np.mean(np.array(list(errors.values()))**2))),
                        'coarse_joint':joint['methods'][method]['joint']}
        print(method,report[method],flush=True)
    (OUT/'grip_collini_refinement.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
