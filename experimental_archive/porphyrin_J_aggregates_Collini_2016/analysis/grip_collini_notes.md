# GRIP analysis — Bolzonello, Fassioli & Collini (2016)
22 December 2026. Source DOI 10.1021/acs.jpclett.6b02433. See
reproduction_notes.md and preliminary_dephasing_audit.md for input
provenance. No original complex experimental arrays were fitted.

## Scope
Fix the covariance diagonal (52,80,80) ps^-1 and vary all three
off-diagonal entries in correlation coordinates (r13,r1f,r3f).
Retain existing finite-pulse four-electronic-state/two-mode model and
the 91x91 complex spectral grids. R/NR at zero waiting time; DQC at
zero first delay, assumed scan 0–150 fs. n=3 per mode, dt=1.5 fs,
scan increment ~3 fs. Relative complex L2 norm per channel, joint
RMS, same objective convention as Mueller but no common noise model.
Reference correlations (0.964370,0.620174,0); all pair bounds satisfied
but correlation determinant -0.314625. This is conditional on
interpreting the reported pure-dephasing constants as simultaneous
Markovian coherence rates. It is not a claim about the actual
experimental state or authors' code.

## Methods/results
Dykstra nearest PSD with fixed diagonal; local quadratic response
metric repair and full nonlinear SLSQP with analytic tangent
Jacobian, box and determinant constraints. Two starting points
agree in objective; no global certificate. All repaired matrices
are PSD within numerical tolerance. Linear absorption invariant.

| Objective | Frobenius (%) | previous fixed SQ (%) | local GRIP (%) | nonlinear GRIP (%) |
|---|---:|---:|---:|---:|
| R | 9.697 | 25.354 | 0.360 | 0.357 |
| NR | 10.259 | 26.749 | 0.415 | 0.413 |
| DQC | 10.917 | 28.511 | 0.341 | 0.339 |
| Joint | 10.303 | 26.902 | 0.384 | 0.382 |

Joint nonlinear correlations (0.8142591,0.6215983,0.0514142);
covariance eigenvalues approximately 0,76.0261,135.9739 ps^-1.
Active metric eigenvalues (0.000686538,0.001362166,2.7081183),
condition 3944.6; no exact off-diagonal null directions.
Stiff eigenvector (-0.008544,-0.999955,0.004041); repair
projection on stiff vector only 0.0414% of its Euclidean norm.
Contrast Mueller (active condition 129, 7 exact null directions,
joint nonlinear discrepancy 3.285%). The two detection schemes
and synthetic reference models are not noise-matched experiments.

Fixing r13 in an extra local GRIP projection gives
(0.964370,0.621533,0.392137) and nonlinear joint discrepancy 1.698%.
This preserves the previously motivated single-exciton coherence
constraint; the earlier fixed-SQ covariance projection had 26.902%.
No full nonlinear fixed-SQ fit was run.

Independent central-difference relative errors of analytic tangents
<3.4e-8, forward reference matches undifferentiated solver. Joint
candidate re-evaluation with n=4, dt=1 fs, scan ~2 fs gives
10.200%, 0.395%, 0.393% for Frobenius, local and nonlinear respectively.
Not a refit at refined resolution. No confidence intervals or
experimental model comparison until the actual data and uncertainties
are available.

## Reproduction
Serial from analysis (several minutes):
```sh
OPENBLAS_NUM_THREADS=1 python grip_collini.py
python plot_grip_collini.py
python validate_grip_collini.py
python fixed_sq_grip_collini.py
```
The run used individual per-objective workers for NR, DQC and joint
after obtaining R in the serial driver; grip_collini_parallel.py
and merge_grip_collini.py preserve that workflow. The merged JSON
includes metric matrices, eigenvectors, optimizer diagnostics,
candidate covariances, cross-channel errors and repair directions.
NPZ contains all response maps. Refined and fixed-SQ checks are
separate JSON outputs, in grip_results/. Figure
grip_collini_comparison.pdf is included in the GRIP Overleaf draft.
Next: incorporate independently informative waiting-time R/NR
measurements, pulse calibration, transfer and noise; profile the
weak correlation plane and distinguish state-gap from site covariance.
