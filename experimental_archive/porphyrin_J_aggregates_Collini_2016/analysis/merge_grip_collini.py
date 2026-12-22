"""Merge separate objective workers into the main reproducibility outputs."""
import json
import numpy as np
from grip_collini import OUT, X0
p=OUT/'grip_collini.json'
report=json.loads(p.read_text())
with np.load(OUT/'grip_collini.npz') as z: data={k:z[k] for k in z.files}
for ch in ['NR','DQC','joint']:
    rec=json.loads((OUT/('part_'+ch+'.json')).read_text())
    report['fits'][ch]=rec
    with np.load(OUT/('part_'+ch+'.npz')) as z:data.update({k:z[k] for k in z.files})
    print(ch, 'merged')
for ch,rec in report['fits'].items():
    G=np.array(rec['metric']);ev,V=np.linalg.eigh(G)
    xc=np.array(rec['methods']['nonlinear_grip']['x']);delta=xc-X0
    norm=np.sqrt(np.diag(G))
    rec['geometry']={'derivative_norms':norm.tolist(),'derivative_cosines':(G/(norm[:,None]*norm[None,:])).tolist(),
        'repair_projection_coefficients':(V.T@delta).tolist(),
        'repair_stiff_fraction_euclidean':float(abs(V[:,-1]@delta)/np.linalg.norm(delta)),
        'correlation_change_norm':float(np.linalg.norm(delta))}
mean=sum(np.array(report['fits'][k]['metric']) for k in ['R','NR','DQC'])/3
assert np.allclose(mean,report['fits']['joint']['metric'],rtol=1e-10,atol=1e-12)
p.write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed(OUT/'grip_collini.npz',**data)
print('complete',flush=True)
