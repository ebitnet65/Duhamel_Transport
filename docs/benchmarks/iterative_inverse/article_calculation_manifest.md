# Article calculation manifest: synthetic inverse recovery and geodesic route

## Record identity

- **Study:** four-parameter complex 2D-spectrum inverse recovery, followed by a
  fixed-endpoint minimum-energy geodesic route and pathway parallel transport.
- **Repository:** `ebitnet65/Duhamel_Transport`.
- **Branch:** `codex/spectral-sensitivity-model-discrimination`.
- **Calculation commits:** `640d7a0` (inverse-recovery pilot) and `70dcbba`
  (geodesic route, figures, and documentation).
- **Status:** deterministic synthetic-data benchmark; no experimental spectrum
  was fitted.
- **Purpose:** establish and visualize a practical workflow in which model
  predictions from an incorrect initial parameter set are updated toward a
  synthetic target, and compare the accepted SAKE route with a physically
  defined shortest route between the initial and recovered models.

## Reproducibility files

| Role | Repository path |
|---|---|
| General model and spectroscopy conventions | `publication_artifacts/final_production_run/test_cases.json` |
| Inverse recovery implementation | `publication_artifacts/final_production_run/run_synthetic_inverse_recovery.py` |
| Inverse recovery plot driver | `publication_artifacts/final_production_run/plot_synthetic_inverse_recovery.py` |
| Geodesic and transport implementation | `publication_artifacts/final_production_run/run_geodesic_inverse_recovery.py` |
| Geodesic figure driver | `publication_artifacts/final_production_run/plot_geodesic_inverse_recovery.py` |
| Inverse recovery results | `publication_artifacts/final_production_run/results/inverse_recovery_n17/` |
| Geodesic results and mesh check | `publication_artifacts/final_production_run/results/geodesic_inverse_recovery_n17/` |
| Geodesic comparison figure | `publication_artifacts/final_production_run/figures/geodesic_inverse_recovery_n17/figure9_geodesic_inverse_recovery.{pdf,svg,png}` |
| Geodesic methods and interpretation | `docs/benchmarks/iterative_inverse/geodesic_constrained_recovery.md` |

Machine-readable calculation details are in
`publication_artifacts/final_production_run/results/geodesic_inverse_recovery_n17/article_calculation_manifest.json`.
The result JSON and NPZ files preserve numeric diagnostics and arrays; this
manifest explains the run-level choices and where each artifact came from.

## Physical model and optical conventions

The Hilbert-space basis is
`(|00>, |10>, |01>, |11>)`: ground, two single-site excitations, and the
biexciton. The Hamiltonian uses site energies `omega_1=1.0`, `omega_2=1.18`,
biexciton anharmonicity `-0.06`, and coherent coupling `J_12`. Thus the
biexciton energy is `omega_1 + omega_2 - 0.06`. The optical dipoles are
`mu_1=mu_2=1` and `mu_esa_scale=1`, including ground-to-single-exciton and
single-to-biexciton transitions as implemented in `exciton_dimer_model.py`.

The Markovian dimer Liouvillian also includes fixed population relaxation
`gamma_1=0.03`, `gamma_2=0.004`; detailed-balance incoherent transfer between
`|10>` and `|01>` with prefactor `k_12` and `beta_12=2.5`; and local site
dephasing rates `gamma_phi_1`, `gamma_phi_2`. For detuning
`Delta=omega_2-omega_1`, the directional transfer rates are
`k_12 exp(-beta_12 Delta/2)` and `k_12 exp(+beta_12 Delta/2)`. Site-1 and
site-2 dephasing act on their respective single-excitation populations and on
the biexciton according to the source model's number-operator conventions.

The calculated signals are complex RP and NRP 2D responses after the third
interaction (`after_G3`) and their complex sum. Both real and imaginary
components are retained. This is not an absorptive-only comparison. Frequency
grids are square with the same excitation and emission range.

## Synthetic inverse problem inputs

The baseline parameter set is the initial model. The target truth is the
`mixed_opposed` four-control case. The controls are stored as scaled
displacements `q` from the baseline, with scales
`(0.04, 0.01, 0.015, 0.015)` for
`(J_12, k_12, gamma_phi_1, gamma_phi_2)`.

| Parameter | Baseline / initial | Synthetic truth | Recovered endpoint |
|---|---:|---:|---:|
| `J_12` | 0.035 | 0.025 | 0.0249929498 |
| `k_12` | 0.006 | 0.009 | 0.0089973102 |
| `gamma_phi_1` | 0.008 | 0.00425 | 0.0042504950 |
| `gamma_phi_2` | 0.012 | 0.01575 | 0.0157443494 |

All values use the repository's model units. The initial scaled displacement
is `(0,0,0,0)` and truth displacement is `(-0.25,0.30,-0.25,0.25)`.

| Setting | Value actually used |
|---|---|
| Waiting times `t2` | `(0.2, 1.0, 4.0)` |
| Frequency range | `[0.82, 1.36]` |
| Frequency grid | 17 points per axis (17 x 17) |
| Linewidth / `eta` | `0.02` |
| Signal | Complex RP + NRP, combined for joint fitting |
| Noise | Independent Gaussian perturbations to real and imaginary parts |
| Noise scale | `1.6312277643` per real/imaginary component, 0.2% of target complex RMS |
| Random seed | `20261207` |
| Parameter bounds | `J_12 in [0,0.2]`; all three dissipative controls in `[0,0.1]` |

The 17-point frequency grid, seed, and noise are command-line run overrides;
they are recorded in `inverse_recovery.json`. The 101-point grid in the
general `test_cases.json` describes the broader spectroscopy benchmark and was
not used for this inverse pilot.

## Inverse algorithm and outcome

The inverse driver builds recentered third-order autodifferentiated Duhamel /
SAKE charts. A bounded trust-region optimizer proposes parameter updates.
Every proposal is evaluated with direct model spectra and accepted only when
the observed complex spectral residual decreases sufficiently. The recovered
endpoint was reached after nine accepted updates.

The relative complex spectral residual to the noisy synthetic target changed
from `0.2985864` at the baseline initial model to `0.00274619` at the recovered
direct-model endpoint. This is a single-seed synthetic recovery demonstration;
it does not establish identifiability under experimental noise or on a finer
grid. The separate common-start reduced pathway maps had a substantial
projection floor and should not be mistaken for the direct endpoint fit.

In the earlier run, PT was evaluated along the accepted SAKE path. In the
geodesic follow-up below, PT is instead evaluated along the geodesic route.
SAKE proposes endpoint updates; PT transports pathway frames along a supplied
route. These are distinct roles.

## Geodesic metric, normalization, and path energy

The geodesic uses the same scaled controls `q` and the following dimensionless
physical-model embedding:

```text
Phi(q) = (H(q)/omega_ref, C_1(q)/sqrt(omega_ref), ..., C_m(q)/sqrt(omega_ref))
omega_ref = (omega_1 + omega_2)/2 = 1.09
G_mu_nu(q) = Re[(partial_mu Phi)^dagger (partial_nu Phi)]
```

Here `H` is the full dimer Hamiltonian, and `C_i` are all square-root Lindblad
collapse operators in the model: fixed relaxation jumps, the two transfer
jumps, and both local dephasing jumps. The factor `omega_ref` normalizes
Hamiltonian and rate-amplitude coordinates to dimensionless form. The metric
is a pullback Euclidean metric on physical generator ingredients, independent
of `t2` and the spectral noise weights. This is a documented metric convention,
not a unique metric on model space. A metric built directly from the assembled
Liouvillian is affine/constant for this example and yields a straight path;
the nonlinear square-root rate coordinates in the chosen embedding yield
modest curvature.

For a path `q(s)`, `s in [0,1]`, its continuous energy is

```text
E[q] = 1/2 integral_0^1 (dq/ds)^T G(q(s)) (dq/ds) ds.
```

For fixed endpoints, the minimizing path is a geodesic with constant metric
speed. By Cauchy-Schwarz, `E >= L^2/2`, where
`L = integral sqrt((dq/ds)^T G (dq/ds)) ds` is metric length; equality holds
at constant speed. Thus minimizing energy over path shape also minimizes
length when the path is parameterized at constant metric speed. The computed
discrete midpoint objective for `N` equal parameter intervals is

```text
E_N = (N/2) sum_(i=0)^(N-1) Delta_q_i^T G((q_i+q_(i+1))/2) Delta_q_i,
Delta_q_i = q_(i+1) - q_i.
```

This “path energy” is geometric distance cost under the chosen metric. It is
not spectral residual, experimental noise, physical energy dissipated, or
computational time. Comparing energy reductions is meaningful only when the
same metric, normalization, endpoints, and discretization convention are used.

The geodesic solver holds the baseline and recovered endpoint fixed and
minimizes over interior vertices, with the original physical parameter bounds
enforced. The initial optimizer iterate is the coordinate-straight path. The
reported route therefore answers: “What is the minimum-distance route in this
physical model metric between these two fitted models?” It does **not** yet
answer whether restricting the endpoint optimizer to a geodesic improves
recovery.

## Geodesic and parallel-transport results

| Quantity | 11 vertices | 21 vertices |
|---|---:|---:|
| Geodesic discrete energy | 0.0011409908 | 0.0011411228 |
| Coordinate-straight discrete energy | 0.0011467288 | 0.0011469200 |
| Energy reduction | 0.5004% | 0.5055% |
| Maximum `q_k` deviation from straight | 0.0075606 | 0.0075767 |
| Maximum `q_phi1` deviation from straight | 0.0097954 | 0.0097956 |
| Maximum `q_phi2` deviation from straight | 0.0042317 | 0.0042361 |
| Maximum `q_J` deviation from straight | 1.0e-7 | 4.1e-7 |

The energy reductions and coordinate deviations are stable under this mesh
refinement. The endpoint is unchanged: the direct complex spectral residual is
`0.00274619` on both paths. Intermediate residual curves for the geodesic and
coordinate-straight routes are close in this example. Therefore the result is
a verified but weakly curved shortest route, not a dramatic prediction gain.

Along the 11-vertex geodesic, the three retained RP and three retained NRP
pathway frames at each waiting time retained full column rank, and every
adjacent frame overlap retained full rank. The largest principal angle was
`0.02262 rad`. Maximum reported frame condition number was `95.04` for the
initial RP frame at `t2=0.2`; this is a frame-conditioning diagnostic, not the
condition number of the physical metric. The maximum condition number of the
physical metric along the geodesic was `9.02`.

## Generated figure

Figure 9 compares the SAKE accepted route and the physical-metric geodesic in
parameter projections and scaled-control coordinates, and compares direct
complex spectral residual along the geodesic and coordinate-straight routes.
It does not plot a PT-reconstructed spectrum; PT here is applied to the
pathway-frame stack, with its transport diagnostics stored in the result JSON
and frames in the NPZ.

![Geodesic-constrained recovery paths](../../../publication_artifacts/final_production_run/figures/geodesic_inverse_recovery_n17/figure9_geodesic_inverse_recovery.png)

## Reproduction commands

Run from the repository root. The inverse calculation is included to establish
the input result; it takes substantially longer than the geodesic and figure
steps.

```bash
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/run_synthetic_inverse_recovery.py \
  --truth-case mixed_opposed --initial-lambda 0 0 0 0 --n-omega 17 \
  --noise-fraction 0.002 --seed 20261207 --max-iterations 9 \
  --output-dir publication_artifacts/final_production_run/results/inverse_recovery_n17

MPLCONFIGDIR=/tmp/mpl-geodesic XDG_CACHE_HOME=/tmp/cache-geodesic \
python publication_artifacts/final_production_run/run_geodesic_inverse_recovery.py \
  --results-dir publication_artifacts/final_production_run/results/inverse_recovery_n17 \
  --output-dir publication_artifacts/final_production_run/results/geodesic_inverse_recovery_n17 \
  --vertices 11

MPLCONFIGDIR=/tmp/mpl-geodesic XDG_CACHE_HOME=/tmp/cache-geodesic \
python publication_artifacts/final_production_run/plot_geodesic_inverse_recovery.py \
  --results-dir publication_artifacts/final_production_run/results/geodesic_inverse_recovery_n17 \
  --inverse-results-dir publication_artifacts/final_production_run/results/inverse_recovery_n17 \
  --output-dir publication_artifacts/final_production_run/figures/geodesic_inverse_recovery_n17
```

## Validation record and limitations

- Both geodesic production scripts passed Python byte-compilation.
- Saved path and spectrum arrays were checked finite; saved first and last
  path vertices were checked against the configured start and recovered
  endpoint.
- Endpoint relative spectral error was checked against the source inverse
  result and matched to numerical precision.
- Full pathway and adjacent-overlap ranks were checked at every saved
  waiting-time/sector combination.
- Figure 9 was rendered as PDF/SVG/PNG and visually inspected.
- A full test suite was not run for this calculation.
- The inverse target is synthetic and one noisy realization; the frequency
  grid is exploratory. A real-data fit, multi-seed uncertainty analysis,
  finer-grid reproduction, and an optimizer constrained to a geodesic
  one-dimensional path remain future work.

## Interpretation guardrails for the paper

1. The endpoint fit demonstrates recovery for a controlled synthetic target;
   it is not evidence of experimental parameter identifiability.
2. The geodesic demonstrates a minimum-distance route under one explicit
   physical metric; a different metric can produce a different route.
3. Parallel transport follows a route and does not choose it.
4. The `0.50%` figure compares path energy only. It does not claim an improved
   spectrum, better endpoint, or lower computational effort.
5. The current calculation constrains the post-fit route, not endpoint search.
