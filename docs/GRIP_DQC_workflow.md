# GRIP finite-pulse spectral comparisons: reproducible workflow

This record documents the December 23, 2026 direct spectra and hold-out
comparisons of the cresyl-violet and porphyrin J-aggregate model benchmarks.
The original archive implementation was verified at commit
`a7bc780e47232cef65ffd761334504fd9d5fd4a3`; the added comparison drivers
were committed at `8b48ca373459b2bf5553b80c33611b859a0c75f8`.
The calculations use reconstructed forward models and synthetic responses,
not measured spectra or inferred experimental uncertainties. They are
reproducible with the scripts below. Do not redistribute imported papers,
local digitization or derived experimental arrays.

## Getting started: a data-based minimal example

Start with [the standalone tutorial](../examples/grip_worked_example/README.md)
before attempting the finite-pulse calculations. It includes a synthetic complex
CSV, explicit metadata and uncertainties, an executable script, notebook, tests,
and an archived numeric summary. It demonstrates the FULL data-to-generator
procedure (initial unconstrained fit, PSD check, noise-whitened Jacobian,
local and exact physical projection, comparison to the data).
Run it with NumPy, SciPy and Matplotlib; no finite-pulse solver is needed.

## Müller: fluorescence-detected 2Q and 1Q–2Q

```bash
cd experimental_archive/cresyl_violet_Mueller_2018/analysis
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 python grip_mueller_dqc.py --refit --out ../data/processed/dqc_comparison
```

The driver imports `reproduce_mueller.py` (Hamiltonian, dipoles, population
relaxation, dephasing conventions, fluorescence readout, pulse envelopes, FFT)
and `grip_mueller.py` (active coherence graph, tangent solver, tree completion).
The default uses the documented order-four analytic super-Gaussian intensity
(FWHM 0.22 eV, carrier 2.138 eV, flat spectral phase). The earlier approximate
digitized laser is local only; if legitimately available, `--digitized` reads
the archive's `data/processed/mueller_laser_digitized.csv`. The default uses
the original Numba solver if available, with a sparse RK4 C++/OpenMP fallback
when Numba is absent. For the fallback a suitable C++17 compiler with OpenMP
is required; on platforms where that is not installed, use Numba.

Workflow:

1. Reconstruct the two rate conventions and their ground-referenced covariance
   matrices. The literal published difference-projector Lindblad model is PSD.
   No repair is required. The separate total-pair-rate counterfactual is non-PSD.
2. Compute the complex spectra for both reference models and the previously
   archived GRIP repairs (the latter use rounded fit coordinates from the
   digitized-input benchmark).
3. Compute both 2Q and 1Q–2Q in the same Fourier window (4.0–4.6 eV by
   1.95–2.35 eV), with common delay grid and fixed reference normalizations.
4. With `--refit`, reoptimize the counterfactual using the *same* analytic
   pulse and 2Q-only, 1Q–2Q-only, or joint objectives. Predict the omitted
   phase signature without using it in that objective. The two phase
   signatures are not independent ordinary SQ and DQC channels.
5. Generate real-part difference maps, full complex relative norms, response
   metrics and weak-direction gains at the reference and repaired anchor.
6. Validate the reduced hierarchy against the complete forward solver,
   analytic tangents against central differences, and spectra against half dt.

Outputs: `grip_mueller_dqc_summary.json`, `grip_mueller_dqc_spectra.npz`,
`grip_mueller_dqc_spectra.pdf/png`, transfer maps, and the separately
labeled `grip_mueller_dqc_transfer_refit.pdf/png` with the same-pulse holdout.
The literal-jump column in the direct figure is deliberately magnified and
labeled. Numerical metrics do not apply this magnification.

Same analytic pulse nonlinear fits, complex discrepancies (%):

| Fit objective | 2Q | 1Q–2Q |
|---|---:|---:|
| 2Q only | 4.614 | 2.415 (held out) |
| 1Q–2Q only | 4.890 (held out) | 2.220 |
| Joint | 4.630 | 2.379 |

These are relative to the counterfactual, not repairs of the literal
published model. The 2Q addition increases the weakest 1Q–2Q direction's
information by a factor 2.43 using normalized summed metrics; all seven
structural null directions remain. Actual experimental noise between the
phase signatures may be correlated, since they come from shared raw data.

## Collini: coherent R, NR and DQC

```bash
cd experimental_archive/porphyrin_J_aggregates_Collini_2016/analysis
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python compare_grip_dqc_collini.py --refine --out ../data/processed/dqc_comparison
```

The driver imports `reproduce_collini.py` (four electronic states, two
vibrational modes, third-order finite-pulse pathway sum and spectrum),
and `grip_collini.py` (tangent RK4, covariance coordinates and PSD constraint).
The quoted literature-rate reference is constructed under the simultaneous
electronic-projector Markovian convention in the supporting information.
Its negative covariance eigenvalue is a conditional model consistency test,
not a conclusion about the actual experiment or original authors' solver.

Workflow:

1. Compute R, NR and DQC reference responses on the benchmark grid: n=3
   vibrational levels per mode, dt=1.5 fs, scan step about 3 fs, frequency
   grid 91x91, DQC evolution 0–150 fs with first interval zero.
2. Evaluate the archived joint nonlinear repair (R/NR/DQC), using the rounded
   (r13,r1f) coordinates and exact rank-two PSD completion for r3f.
3. Fit a PSD model using R and NR alone, from two deterministic starts.
   Recompute the DQC map but do not include it in the optimization.
4. Compare signed real map differences on a common scale and complex relative
   spectral norms; compute summed and mean response metrics at the reference
   and physical anchors.
5. Independently check the tangent-forward response with the original forward
   solver, Jacobians by central differences, and ordered impulsive DQC
   blindness to r13.
6. With `--refine`, recompute all fixed-parameter DQC predictions at n=4,
   1 fs integration and 2 fs scan step. No reoptimization at refined resolution.

Outputs: `summary.json`, `spectra.npz`, `refined_dqc.npz` and
`grip_collini_dqc_comparison.pdf/png` plus the refined plot.
`--plot-only` with the same `--out` path regenerates the figures from saved arrays.

| DQC comparison | Complex discrepancy | Refined (fixed parameters) |
|---|---:|---:|
| Joint GRIP (in sample) | 0.345% | 0.357% |
| R/NR alone (DQC held out) | 0.351% | 0.364% |

DQC is not a strong preferential probe of the weak r13 direction in this
model: at the reference the summed metric eigenvalues change from
(0.001530,0.002737,5.0697) to (0.002060,0.004087,8.1244). Equal mean channel
weights yield smallest-eigenvalue ratio 0.897. This motivates the earlier
waiting-time design. Fixed-ground-referenced variances leave the 0f
dephasing rate unchanged, and the dominant 1f readout is preserved by GRIP.

## Numerical versus experimental inference

The case-study relative complex channel norms are not whitened experimental
likelihoods. Summed normalized metrics interpret an additional channel as an
additional unit of relative weight; mean metrics keep total weight fixed. A
positive additive metric does not imply better conditioning, and neither
convention gives statistical precision without calibrated covariance and
measurement-resource information. The held-out predictions are model
diagnostics, not validation against independent experimental data. Boundary
derivatives describe the formal continuation in ambient correlation
coordinates; feasible directions at the PSD boundary must be considered
separately.

The private GRIP Overleaf development notes contain all formulas, figures,
numerical summaries and caveats. Generated finite-pulse arrays are kept out
of the public repository.
