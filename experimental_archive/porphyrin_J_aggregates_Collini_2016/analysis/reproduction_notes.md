# Collini 2016 reproduction and CP-constrained comparison

2026-12-22. Source: Bolzonello, Fassioli & Collini, JPCL 7, 4996–5001 (2016), DOI 10.1021/acs.jpclett.6b02433; Fig. 1/2, SI S.8–S.10, S.17–S.24, S.38–S.55 and S4.3. This is a first independent simulation, not an exact replication of the authors' numerical pipeline or a fit to experimental data.

## Reproduction

The script uses the SI electronic 0,1,3,f=1,2 Hamiltonian, two harmonic modes (258/334 cm^-1), off-diagonal vibronic coupling 0.24 and 0.20 times each frequency, and electronic projectors for pure dephasing. It leaves transfer absent, as in the original effective model. Units: wavenumbers are converted to rad/fs by 2 pi c; rates ps^-1 to fs^-1. The initial vibrational distribution is Boltzmann at 295 K (assumption). A 13-site open hard-core chain supplies transition dipoles, including relative signs of one-to-two-exciton transitions; the ground-to-bright dipole normalizes all amplitudes. Actual numerical dipoles, laser profile, vibrational cutoff, and precise DQC scan and processing were not supplied. Gaussian transform-limited laser intensity FWHM 450 cm^-1, center 20420 cm^-1, was estimated visually from Fig. 1; no digitization or experimental arrays used. Three-pulse phase-matched perturbative density-matrix evolution uses a subset hierarchy, summing all six pulse label orders, then Fourier transforms the detected coherence and scanned interval. The rotating frame uses the laser center and coherence-order blocks. The SI sixth-order super-Gaussian emission-time filter is included. The numerical detection interval ends at 200 fs; the finite-pulse calculation includes emission before the last pulse center. RP/NR scan from 0 to 75 fs; DQC scan from 0 to 150 fs (assumed), compared on the Fig. 2 frequency axes. Waiting time zero (RP/NR), first delay zero (DQC). No fitting or manual peak repositioning. Other experimental waiting-time series and exact finite-pulse processing have not been reproduced.

## Controlled PSD constraint

Reported K (ps^-1) has eigenvalues (-9.26513,80,141.26513). Fix all variances and the complete single-exciton 1,3 block A. For b=(K1f,K3f), constrain b^T A^-1 b <= Kff. Euclidean project original b=(40,0) onto this ellipse (1e-6 interior margin in Schur complement), yielding (25.39723,10.92431). The eigenvalues become approximately (2.89e-8,72.10015,139.89985). Gamma1f changes 26 -> 40.60277, Gamma3f 80 -> 69.07569; all four other coherence rates stay fixed. This is one physically admissible comparison at fixed SQ properties, not a full spectral optimization. K is a state-energy covariance, not a site covariance.

## Results

The calculated baseline qualitatively reproduces the diagonal-elongated RP feature, antidiagonal-elongated NR feature, and opposite-sign DQC peaks. The spectra are not pixel-identical to Fig. 2; in particular the weak dispersive lobes/relative amplitudes differ. In finite-pulse refined run n=4 per mode, dt=1 fs, ~2 fs scan increments, relative complex L2 difference PSD vs original is 25.08% RP, 26.47% NR, 28.21% DQC; absorption difference ~3e-16. After independent optimal global complex amplitude/phase adjustment (least-squares scalar per sector): 13.79%, 14.47%, 15.46%, respectively. Combined refinement from n=3, dt=1.5 fs, ~3 fs scan increments changes simulated spectra by 0.89–1.21%, much smaller than the covariance effect. This is a numerical stability check, not exhaustive basis, pulse-shape, time-window, or processing convergence. See validation.json. A uniform coherent electronic state under the reported dephasing alone develops a negative density eigenvalue ~-0.002135 at 1 fs, whereas the repaired dephasing map gives nonnegative eigenvalues; this is a proof-of-principle positivity witness on the model, not an observed experimental density state.

## Re-run

Use Python with NumPy, SciPy, Matplotlib. From this directory:
```sh
python reproduce_collini.py --out reproduction_impulsive
python reproduce_collini.py --finite --out reproduction_finite --scan-step 3 --dt 1.5
python reproduce_collini.py --finite --n 4 --dt 1 --scan-step 2 --out reproduction_finite_refined
python validate_collini.py
```
Each run records complex spectra/axes and both covariances in spectra.npz, settings and relative errors in summary.json, and comparison/linear plots. In comparison.png, reported and PSD maps share the per-sector reported real maximum normalization; difference row has its own color scales relative to the same reported peak.

## Next

Fit the actual experimental RP/NR/DQC arrays jointly with K=B B^T, allow calibration/phasing and the dipoles/pulse profile to vary within experimental constraints, and assess whether the physical model can explain all data. A constrained fit relative to the reported theoretical spectra could be a useful intermediate benchmark. The raw data are not available yet; neither improvement/degradation versus experiment nor a unique physical K has been established. Treat the quoted rates as phenomenological inputs and confirm original conventions/implementation with authors.

## GRIP extension (2026-12-22)
The three-projection response-metric comparison for R, NR, DQC and
joint data is complete. See [grip_collini_notes.md](grip_collini_notes.md)
for assumptions, detailed numerical results, refined validation and
comparison with the Mueller model. All simulations remain synthetic.
