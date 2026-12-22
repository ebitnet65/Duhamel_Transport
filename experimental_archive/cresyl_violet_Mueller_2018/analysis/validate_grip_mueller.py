"""Re-evaluate all fitted coordinates at half integration step."""
import json
import numpy as np
from grip_mueller import Model, X0, OUT, CHANNELS

p=json.loads((OUT/'grip_mueller.json').read_text())
m=Model(.375)
dat=np.load(OUT/'grip_mueller.npz')
v={}
for k,chs in [('2Q',['2Q']),('1Q2Q',['1Q2Q']),('joint',list(CHANNELS))]:
    _,J=m.evaluate(X0,chs);G=J.T@J;old=dat['G_active_'+k]
    v[k]={'metric_relative_error':float(np.linalg.norm(G-old)/np.linalg.norm(G)),
          'objective_errors':{}}
    assert v[k]['metric_relative_error']<1e-4
    for name,rec in p['fits'][k]['methods'].items():
        e=m.error(np.array(rec['x']),chs)
        err=abs(e-rec['objective'])
        assert err<1e-5
        v[k]['objective_errors'][name]={'refined':e,'absolute_difference':err}
    print(k,v[k],flush=True)
(OUT/'grip_mueller_refinement.json').write_text(json.dumps(v,indent=2)+'\n')
