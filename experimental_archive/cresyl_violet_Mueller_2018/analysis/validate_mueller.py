"""Independent algebraic checks and numerical integration convergence."""
import numpy as np
from reproduce_mueller import covariances, rates, TD, M, W, OUT, LABELS
c=covariances()
# Direct Lindblad dissipator action on each coherence, independent of covariance recovery.
direct=np.zeros((6,6))
for i in range(6):
    for j in range(6):
        for (m,n),t in TD.items():
            v=np.eye(6)[m]-np.eye(6)[n]
            direct[i,j]+=500/t*(v[i]-v[j])**2
np.testing.assert_allclose(direct,rates(c['literal']),atol=1e-12)
assert np.linalg.eigvalsh(c['literal']).min()>0
assert np.linalg.eigvalsh(c['total_unconstrained']).min()<0
assert np.linalg.eigvalsh(c['total_psd']).min()>-1e-7
np.testing.assert_allclose(c['total_psd'].diagonal(),c['total_unconstrained'].diagonal())
np.testing.assert_allclose(M.sum(axis=0),0,atol=1e-16)
np.testing.assert_allclose(W,[0,1,1,1,.5,.5])
a=np.load(OUT/'mueller_spectra.npz')
b=np.load(OUT/'mueller_spectra_fine.npz')
for k in a.files:
    if k.endswith('_time'):
        err=np.linalg.norm(a[k]-b[k])/np.linalg.norm(b[k])
        print(k, 'dt convergence',err)
        assert err<1e-4
a=np.load(OUT/'mueller_spectra_digitized.npz')
b=np.load(OUT/'mueller_spectra_digitized_long.npz')
for k in a.files:
    if k.endswith('_time'):
        err=np.linalg.norm(a[k]-b[k])/np.linalg.norm(b[k])
        print(k, 'pulse truncation sensitivity',err)
        assert err<.02
print('All checks passed.')
