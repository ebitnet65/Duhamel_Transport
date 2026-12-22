# GRIP projection of the Mueller counterfactual model — 2026-12-22

## Scope and provenance
The original Mueller et al. six-state Lindblad model is PSD by construction
(DOI 10.1021/acs.jpclett.8b00541). The projection below starts instead
from the non-PSD **counterfactual total pure-coherence rate** interpretation
of the SI, as documented in the system README. This is a synthetic
model-comparison benchmark, not a fit to actual experimental arrays.
Uses the prior digitized laser profile, flat spectral phase, 144 fs
pulse padding, 0.75 fs RK4, fourth-order finite-pulse action response,
and 0:3:90 fs delay grid. The ground-referenced variances and all
energies, dipoles, relaxation rates and detection parameters are fixed.
No experimental noise calibration; use each windowed complex map
normalized by its own reference norm, and joint RMS, not independent
pixel likelihoods. The literature archive keeps digitized inputs and
generated spectra local.

## Exact reduction and metric
The fixed covariance diagonal, state order (erel,e,e',f,f'), is
[25,200,25,25,25] ps^-1. Ten off-diagonal coordinates are allowed.
Graph reachability from the ground population to the integrated
fluorescence readout leaves 41/115 hierarchy states in both channels.
The only varying excited-state coherence pairs on these paths are
e-e', e-f, e'-f'. All seven remaining coordinates have exact zero
derivatives and cannot be determined even jointly under these
assumptions. Reference normalized correlations of active pairs:
sqrt(2), sqrt(2), 0.5. The active graph is a tree f-e-e'-f';
erel is isolated. Any three correlations in [-1,1] admit an exact
PSD completion by multiplying correlations along paths; erel is
assigned independent noise. This is a completion convention, not an
inference of inactive entries. Frobenius repair instead operates in
the full covariance space with fixed diagonal.

Direct differentiation of the RK4 response hierarchy is checked
against independent central differences using the unpruned solver.
Metric is J^T J on stacked real/imaginary relative spectra, not the
state-generator metric. Joint metric is (G_2Q + G_1Q2Q)/2. Active
eigenvalues (ascending):
- 2Q: 0.000198677, 0.02084585, 0.04267191.
- 1Q-2Q: 0.000184748, 0.00635455, 0.00746735.
- joint: 0.000194184, 0.01361687, 0.02505050.
Weakest eigenvector dominated by e-e'; joint rank remains 3.

## Comparison
Relative nonlinear spectral discrepancy, percent, after each repair:

| objective | unweighted Frobenius | prior weighted covariance | local GRIP | nonlinear GRIP |
|---|---:|---:|---:|---:|
| 2Q | 15.309 | 4.457 | 3.836 | 3.794 |
| 1Q-2Q | 5.520 | 2.683 | 2.567 | 2.562 |
| joint | 11.507 | 3.679 | 3.304 | 3.285 |

Unweighted Frobenius uses converged Dykstra projection. Prior weighted
repair is separately reported to avoid comparing GRIP against an
artificially unfavorable comparator. Local GRIP solves a bounded
linear least-squares problem. Nonlinear GRIP uses exact tangent
Jacobians in bounded least squares from three deterministic starts.
All three starts agree in cost to numerical tolerance, not a
certification of global optimality. Full covariances PSD to tolerance.

Nonlinear selected (e-e',e-f,e'-f'):
- 2Q: (-1.000,1.000,0.460).
- 1Q-2Q: (0.303,1.000,0.494).
- Joint: (-0.557,1.000,0.468).

Local joint selects (-0.085,1.000,0.458); inexpensive local repair
has similar error but different sloppy coordinate. This is
a projection of a synthetic reference, not recovered experimental
correlations. Relative objective differences for the same fit
coordinates at half integration step < 2.5e-6 absolute;
metric relative errors < 2.5e-5. Independent derivative relative
errors < 6e-9. Need original data and noise model to establish
statistical distinguishability or confidence intervals.

## Reproduce
Run from analysis:
```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=6 python grip_mueller.py
python validate_grip_mueller.py
python plot_grip_mueller.py
```
Outputs: data/processed/grip_mueller.json and .npz (full 10x10
and active 3x3 metrics, candidate covariances and complex windowed
spectra); grip_mueller_refinement.json; two vector figures
grip_projection_schematic.pdf and grip_mueller_comparison.pdf.
Both figures and the projection analysis have been incorporated
into the GRIP Overleaf project.

## Detailed response geometry and nonlinear profiles

Additional analysis (2026-12-22) uses the reference and the three
nonlinear repairs from the initial GRIP calculation above. See
`grip_mueller_geometry.py` and `grip_mueller_timing.py`.
Individual/combined metric matrices, derivative cosines, conditional
Schur coefficients, eigendirections, metric at the fitted points,
and gradients of half squared discrepancy are in
`data/processed/grip_mueller_geometry.json`.

* $ee'$ derivative is only supported in count sectors (1,1,0)
  and (1,0,1) for 2Q; (0,1,1) and (1,0,1) for 1Q–2Q. Each
  has a later-pulse interaction before completion of the earlier
  interactions. In a strictly ordered disjoint-pulse limit this
  sensitivity vanishes. On the finite-pulse reference time grid,
  95.95% of squared derivative magnitude occurs at first delay
  <=15 fs in 2Q, and at second delay <=15 fs in 1Q–2Q.
  Both delays >15 fs contain only 2.06%. These are unwindowed
  time-domain derivative weights, not experimental information
  fractions. The complex derivative arrays transpose between
  channels at this calculated reference to <1e-14 relative error.
* Joint derivative norms (0.0162,0.1174,0.1575); cosine of ee'
  and ef derivatives -0.486. The unconstrained compensated q
  slope in the other two coordinates is (0.0688,0.0145).
* The nonlinear repairs all hit r_ef=1. The metric on the fixed
  r_ef face has eigenvalues (2.48e-5,0.0386) for 2Q, (6.12e-5,
  0.00733) for 1Q–2Q, and (3.20e-5,0.02326) jointly. At
  q=-1 the face plane also has a one-sided admissible direction.
* At each q in a 21-point grid and the three minimizing values
  (endpoint duplicates to numerical tolerance), reoptimize both
  other active coordinates with bound-constrained nonlinear
  least squares using analytic tangent derivatives. All converge
  with scaled first-order optimality <2.3e-10, without certifying
  a global optimum. r_ef saturates the bound across the grid.

| Channel | q at min | min (%) | max (%) | excess (percentage points) |
|---|---:|---:|---:|---:|
| 2Q | -1 | 3.794 | 4.255 | 0.461 |
| 1Q–2Q | 0.303 | 2.562 | 2.674 | 0.112 |
| joint | -0.557 | 3.285 | 3.544 | 0.259 |

No uncertainty model was assumed; none of these profiles should be
interpreted as a confidence interval or experimental covariance estimate.
The profile and time sensitivity maps, with common normalization,
appear in `grip_mueller_geometry.pdf` and Figure 3 of Overleaf.

Additional reproduction commands from analysis:
```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=6 python grip_mueller_geometry.py
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=6 python grip_mueller_timing.py
python plot_grip_geometry.py
```
