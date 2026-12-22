"""Reproduce covariance and spectral invariance checks; compare finite runs."""
import json
from pathlib import Path
import numpy as np
from reproduce_collini import K0, psd_repair, rates, Model, SECTORS

def main():
    root=Path(__file__).parent
    k=psd_repair(K0)
    assert np.linalg.eigvalsh(k).min()>0
    assert np.allclose(k[:2,:2],K0[:2,:2])
    assert np.allclose(np.diag(k),np.diag(K0))
    assert np.allclose(rates(K0)[np.triu_indices(4,1)],[26,40,40,3.8,26,80])
    # Uniform pure state exposed to electronic dephasing only.
    assert np.linalg.eigvalsh(np.exp(-.001*rates(K0))/4).min()<0
    assert np.linalg.eigvalsh(np.exp(-.001*rates(k))/4).min()>0
    m0,m1=Model(K0,2),Model(k,2)
    for q in [-2,2]:
        assert np.allclose(m0.L[q].toarray(),m1.L[q].toarray())
    assert np.allclose(m0.linear(np.array([20380.,20400.,20600.])),m1.linear(np.array([20380.,20400.,20600.])),atol=1e-10)
    a=np.load(root/'reproduction_finite/spectra.npz')
    b=np.load(root/'reproduction_finite_refined/spectra.npz')
    for axis in ['omega1','omega2','omega3']: assert np.array_equal(a[axis],b[axis])
    stats={}
    for sec in ['linear',*SECTORS]:
        ra,rb=b['reported_'+sec].ravel(),b['psd_'+sec].ravel()
        alpha=np.vdot(rb,ra)/np.vdot(rb,rb)
        stats[sec]={'refinement_relative_l2_reported':float(np.linalg.norm(ra-a['reported_'+sec].ravel())/np.linalg.norm(ra)),
                    'refinement_relative_l2_psd':float(np.linalg.norm(rb-a['psd_'+sec].ravel())/np.linalg.norm(rb)),
                    'relative_l2_fixed_amplitude':float(np.linalg.norm(rb-ra)/np.linalg.norm(ra)),
                    'relative_l2_after_complex_scale':float(np.linalg.norm(alpha*rb-ra)/np.linalg.norm(ra)),
                    'peak_abs_ratio':float(np.abs(rb).max()/np.abs(ra).max())}
    (root/'reproduction_finite_refined/validation.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))
    print('Rate, PSD, positivity witness, DQC free-evolution and absorption invariance assertions passed.')
if __name__=='__main__': main()
