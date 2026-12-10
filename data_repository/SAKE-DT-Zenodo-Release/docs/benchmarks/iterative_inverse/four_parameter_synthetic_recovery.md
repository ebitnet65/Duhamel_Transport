# Four-parameter synthetic spectrum recovery

## Purpose

This pilot tests the intended inverse problem: start with the known baseline
dimer prediction, compare it with a synthetic target generated at different
parameters, and recover the target parameters by transport. The optimizer uses
third-order SAKE charts to propose updates. Direct complex-spectrum evaluation
accepts or rejects every proposal. Parallel transport is evaluated on the same
accepted parameter path.

This is a synthetic-data pilot, not a fit to experimental measurements and not
the final fine-grid production run.

## Model and protocol

The model is the four-level SU(2) x SU(2) dimer in
`publication_artifacts/final_production_run/test_cases.json`. It includes the biexciton
anharmonicity, local site dephasing, and incoherent transfer between the two
single-exciton states. The four fitted controls are
`(J_12, k_12, gamma_phi_1, gamma_phi_2)`; all other model and optical parameters
are held fixed.

The synthetic truth is the `mixed_opposed` test case, with scaled displacement
`(-0.25, 0.30, -0.25, 0.25)` from the baseline. The initial guess is the
baseline model (`lambda = 0`). The observation contains combined complex RP +
NRP spectra at all three waiting times `(0.2, 1, 4)`, on a 17 x 17 grid over
`[0.82, 1.36]` with `eta=0.02`. Independent Gaussian noise is added to the real
and imaginary parts with standard deviation 0.2% of the target RMS and seed
`20261207`.

The fit minimizes the joint complex spectral residual over the three waiting
times. Each iteration builds a local third-order Duhamel/SAKE chart, optimizes
inside a scaled-control trust region, evaluates the proposal with direct model
spectra, and accepts it only when the direct residual decreases sufficiently.
The truth is used to define the synthetic data; the optimizer does not use the
truth parameters as a fit constraint or regularizer. Physical bounds keep all
four controls nonnegative for this positive-coupling example.

## Results

| Parameter | Initial guess | Synthetic truth | Recovered |
|---|---:|---:|---:|
| `J_12` | 0.035000 | 0.025000 | 0.02499295 |
| `k_12` | 0.006000 | 0.009000 | 0.00899731 |
| `gamma_phi_1` | 0.008000 | 0.004250 | 0.00425050 |
| `gamma_phi_2` | 0.012000 | 0.015750 | 0.01574435 |

Nine proposals were accepted. The relative complex spectral residual to the
noisy target fell from 29.86% at the initial guess to 0.2746% for the recovered
direct model. At the endpoint, the recentered local SAKE prediction had 0.2750%
error. The PT prediction made locally along each accepted step had 0.2750%
error as well.

Common-start maps tell a different story. Contracting the accumulated SAKE and
PT coefficient maps against the initial reference signals gives endpoint
errors of 17.30% and 17.56%, respectively. Directly projecting the endpoint
states into the initial reduced pathway basis gives 16.96% error. This is the
fixed initial-basis projection floor: local recentering tracks the target
accurately, while a single three-channel starting span does not represent the
whole path accurately. The result shows why the inverse workflow must retain
local predictions and direct validation alongside any common-start weight
history.

The PT implementation first transports orthonormal polar frames. To compare
spectra in the raw pathway coordinates used by the reference signals, each PT
map is converted using the positive frame factors `H` from `F = Q H`:

```text
A_step = H_current^{-1} U_step^dagger H_next
```

The common-start map is composed/converted in the same raw coordinates. These
are coefficients for the three retained independent RP or NRP pathway
channels per waiting time. They are not a decomposition into the 16 individual
Liouville-vector entries; Figure 8 labels them as pathway mixing for that
reason.

For this run, the retained RP channels were `RP-L-L+R+`, `RP-L-R+L+`, and
`RP-L-R+R+`; the retained NRP channels were `NRP-R+L-L+`, `NRP-R+L-R+`, and
`NRP-R+R-R+`. The NPZ stores the full complex coefficient matrices, while the
figure plots the magnitudes of the six off-diagonal entries in each sector.

## Figures and data

- `publication_artifacts/final_production_run/figures/inverse_recovery_n17/figure7_inverse_recovery_trajectory.{png,pdf,svg}` shows the accepted parameter path and direct, local SAKE, common-start SAKE/PT, and initial-basis projection residuals.
- `publication_artifacts/final_production_run/figures/inverse_recovery_n17/figure8_common_start_pathway_mixing.{png,pdf,svg}` shows off-diagonal pathway coefficient magnitudes relative to the common initial basis.
- `publication_artifacts/final_production_run/results/inverse_recovery_n17/inverse_recovery.json` contains configuration and numerical summaries.
- `publication_artifacts/final_production_run/results/inverse_recovery_n17/inverse_recovery_arrays.npz` contains the spectra, accepted parameter sequence, and local/common-start coefficient maps.
- `publication_artifacts/final_production_run/results/inverse_recovery_n17/inverse_recovery_attempts.json` records all optimizer proposals, trust ratios, direct validation residuals, and acceptance decisions.

## Reproduction

```bash
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/run_synthetic_inverse_recovery.py \
  --truth-case mixed_opposed \
  --initial-lambda 0 0 0 0 \
  --n-omega 17 \
  --noise-fraction 0.002 \
  --seed 20261207 \
  --max-iterations 9 \
  --output-dir publication_artifacts/final_production_run/results/inverse_recovery_n17

MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/plot_synthetic_inverse_recovery.py \
  --results-dir publication_artifacts/final_production_run/results/inverse_recovery_n17 \
  --output-dir publication_artifacts/final_production_run/figures/inverse_recovery_n17
```

The inverse driver completed with nine accepted updates and finite output
arrays. Both figure files were regenerated and visually inspected. Python
byte-compilation passed. No general test suite was run for this pilot.

## Limits and next validation

The 17-point grid is deliberately coarse and the result uses one noise seed.
The same noisy target is used at all three waiting times, so this is a joint
fit rather than a held-out-time prediction. The SAKE optimizer determines the
accepted route; PT is scored locally along that route, not through an independent
PT-driven optimizer. The reduced common-start basis contains three retained
pathways per sector. Consequently, these results establish that the four
parameters can be recovered in this controlled synthetic example, but they do
not establish robustness to measurement noise, identifiability for real data,
or superiority of either transport method.

Next production work should raise the frequency resolution, repeat independent
noise realizations and starting guesses, check held-out waiting-time and
spectral-window prediction, and compare an independently optimized PT path.
