"""Time-domain diagnostic of the overlap-induced e-e' sensitivity."""
import json
import numpy as np
from grip_mueller import Model, X0, CHANNELS, solve_tangent, W, OUT
def main():
    m=Model(.75); results={}; arrays={'delay_fs':m.delays}
    T1,T2=np.meshgrid(m.delays,m.delays,indexing='ij')
    for ch in CHANNELS:
        d,a,b,k,c,st,ends,dd=m.graphs[ch]
        t=solve_tangent(m.delays,m.dt,m.pulse,m.pad,d,a,b,k,c,st,ends,dd,W)
        arrays[ch+'_time']=t
        results[ch]={}
        for z,coord in enumerate(['ee_prime','ef','e_prime_f_prime'],1):
            val=abs(t[z])**2;den=val.sum()
            results[ch][coord]={'tau_le_15_fraction':float(val[T1<=15].sum()/den),
                                't_le_15_fraction':float(val[T2<=15].sum()/den),
                                'both_gt_15_fraction':float(val[(T1>15)&(T2>15)].sum()/den)}
    a=arrays['2Q_time'][1];b=arrays['1Q2Q_time'][1].T
    results['reference_ee_prime_transpose_relative_error']=float(np.linalg.norm(a-b)/np.linalg.norm(a))
    np.savez_compressed(OUT/'grip_mueller_timing.npz',**arrays)
    (OUT/'grip_mueller_timing.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
