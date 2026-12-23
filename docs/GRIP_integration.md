# GRIP in the SAKE-DT workflow

Development record: 2026-12-23.

## Scope and motivation

GRIP (geometric response inversion and projection) is an optional physical
consistency stage for a phenomenological or recovered endpoint. It is not a
second inversion engine and is not evidence by itself for a new physical
mechanism. The existing response and tangent implementations remain authoritative.

1. Recover an endpoint q0 by the ordinary SAKE/SAKE-DT inversion, or take a
   reported phenomenological parameter set as the formal reference.
2. Evaluate the same fitted spectral response O(q0) and its Jacobian J(q0);
   pack complex arrays as real followed by imaginary quadratures. Use the same
   weights, grid, probe set, and waiting times as in the inversion.
3. Check model-specific physicality. If the endpoint is physical, return it
   unchanged. In particular, the three-control Lindblad dimer's bounded
   nonnegative-rate fit already satisfies its dissipative constraints.
4. Otherwise minimize the local response cost
   `||W J(q0) (q - q0)||²` over the specified physical set. The metric is
   `I = J.T W.T W J`, evaluated at q0. No inverse metric or hidden ridge is
   introduced. The Euclidean feasible warm start is a numerical device, not
   a claim about the physical metric.
5. Optionally refine against the exact nonlinear prediction distance
   `||W [O(q) - O(q0)]||²`. This uses the same forward response and tangent,
   not a different Hamiltonian or dissipator.
6. Keep both the initial and projected endpoints, the local and nonlinear
   costs, the weighted data residual change (if measured data were supplied),
   and the singular values/rank. If the result is used for subsequent
   transport, explicitly select the physical endpoint. Recompute the
   transport chart/Jacobian there rather than reusing derivatives at q0.

Only the post-fit endpoint stage is implemented here: this is not a change to
SAKE-DT's transport rule, nor a projection at every optimizer iteration.
A direct physically constrained fit to measured data is a separate objective
and should be performed if that is the scientific goal. GRIP can reveal the
spectral consequence of a physicality constraint; it cannot establish a
unique generator or resolve a genuine model/observable mismatch by itself.

## API

Install the package in an environment with NumPy/SciPy:
`python -m pip install -e .`. JAX is optional for explicitly supplied analytic
or Duhamel Jacobians; for automatic differentiation install `.[autodiff]`.

```python
from sake_dt.grip import correlation3_set, project_endpoint

# Example for three real correlations in order (r12, r13, r23),
# with fixed positive ground-referenced variances.
# O returns the complex spectrum array, Jacobian has the original
# spectrum shape plus a trailing control axis.
result = project_endpoint(
    observable=O, endpoint=q_fit,
    physical_set=correlation3_set(bounds=(-0.99, 0.99)),
    jacobian_fn=J, weights=W, observed=y,
)
print(result.status, result.rank)
print(result.original.parameters, result.endpoint)
print(result.selected.delta_data_residual_squared)
```

`O, J, q_fit, W, y` are the model-specific response, analytic/AD Jacobian, fit
result, residual weight factor, and observations. If `jacobian_fn` is omitted,
the existing `spectral_observability.observable_jacobian` JAX interface is used.
Provide `nonlinear=False` for the local projection only. The input endpoint
and prior inversion results are not overwritten. `result.to_dict()` is
JSON-compatible; `result.endpoint` returns a copy of the selected endpoint.

### Weighting and interpretation

- With complex data, the real residual vector is
  `[Re(O).ravel(), Im(O).ravel()]`. A Jacobian for complex outputs must have
  the same complex representation.
- A scalar, diagonal residual/observation weight, or explicit square matrix
  W is supported. W multiplies the residual (not the squared residual).
  For known independent Gaussian quadratures use inverse standard deviations;
  for a full covariance use a whitening factor W satisfying
  `W.T @ W = Sigma^{-1}`. Without calibrated noise this is a response
  distance, not a Fisher information matrix or a chi-squared statistical test.
- Scalar/diagonal weighting is applied without allocating a dense
  residual-space matrix; both GRIP and the pre-existing spectral information
  functions call the shared `apply_residual_weights` interface.
- For joint measurements, stack compatible observables and their derivatives;
  the exact same weighting and stacking must be used in both objectives.
  A held-out spectrum must not contribute to the projection metric. Evaluate
  its response independently at the selected endpoint.
- Numerical rank is based on singular values of WJ in supplied coordinates.
  Weak and null modes can permit repairs with little spectral cost, but a
  rank-deficient metric does not define a unique minimizer. The feasible
  seed and numerical algorithm can select among equivalent solutions.

### Physical constraints

For three real ground-referenced correlations and positive fixed diagonal
variances, C = diag(sqrt(v)) R diag(sqrt(v)), so positive semidefiniteness
of R implies positive semidefiniteness of C. `correlation3_set` imposes the
box constraints and the determinant inequality
`1 + 2*r12*r13*r23 - r12² - r13² - r23² >= 0`, then verifies the smallest
eigenvalue independently. For a different generator or parameterization,
construct a `PhysicalSet` with a feasible seed, explicit nonnegative
constraint margins (and preferably a Jacobian), bounds, and independent
physicality check. This is not an unrestricted Kossakowski-matrix or full
GKSL solver. A covariance check suffices only for the specified dissipative
family with other required physical conditions already enforced.

The formal reference observable must remain finite and differentiable at q0
and at optimizer trial points; do not evaluate square-root Lindblad collapse
operators at negative rates or assume every intermediate trial is physical.
SLSQP is a local numerical solver, including for the nonlinear projection;
singular strata or poor conditioning may defeat it. Failed optimization or a
failed physicality check raises instead of handing a repaired endpoint to
downstream analysis. No global optimum is certified.

## How the code is wired into the existing workflow

- `sake_dt/grip.py`: public reusable constrained projection and result objects.
- `spectral_observability.py`: shared, memory-efficient residual weighting and
  the existing complex/real Jacobian interface.
- `dimer_endpoint_inversion.py`: opt-in `grip_dimer_endpoint` wrapper for the
  existing fixed-waiting-time packed spectral recovery. It checks the original
  inversion succeeded and uses the same relative residual normalization.
  The default dimer's physical rate domain is already imposed during fitting;
  there is no nontrivial correction to be expected in this model.
- `run_dimer_endpoint_recovery.py --grip-check`: saves a separate `grip` record
  in the result JSON after a successful recovery. The ordinary recovery JSON
  and behavior are unchanged by default.
- `examples/grip_worked_example/run_sake_dt_grip.py`: end-to-end synthetic
  complex spectral data example using the package instead of the archived
  example-specific GRIP solver.
- `experimental_archive/porphyrin_J_aggregates_Collini_2016/analysis/run_sake_dt_grip.py`:
  applies the package to the existing analytic finite-pulse response/Jacobian;
  no archived scripts or comparison results are overwritten.

## Reproduction and validation

From the repo root, after installing sake-dt or with the root on PYTHONPATH:

```bash
python -m unittest -v test_grip
python -m examples.grip_worked_example.run_sake_dt_grip
python experimental_archive/porphyrin_J_aggregates_Collini_2016/analysis/run_sake_dt_grip.py --quick
# Requires JAX:
python run_dimer_endpoint_recovery.py --grip-check --output dimer_with_grip.json
```

For the first three commands, NumPy/SciPy are sufficient (the existing
Collini solver also uses Matplotlib). The fourth requires JAX. In the integration
environment JAX was unavailable: the real JAX dimer recovery regression was
included but skipped, while the same endpoint wrapper was exercised with a
supplied analytic packed response. The new test suite ran 10 tests (9 passed,
1 skipped). Tests cover identity, complex full whitening, PSD repair,
rank deficiency/rank zero, invalid input, solver failure, weighting with a large
residual vector, the real bundled synthetic data regression, and dimer
wrapper normalization.

### Synthetic data regression

The package reproduces the example's fit from 303 complex synthetic data
points (606 real quadratures), with independent known Gaussian noise. The
unconstrained fit has a small negative correlation eigenvalue (about -0.0117).
The reported distances are squared whitened norms:

| Quantity | Shared implementation |
|---|---:|
| Unconstrained data chi-squared | 595.719809 |
| Local projected delta data chi-squared | 0.015583 |
| Nonlinear projected delta data chi-squared | 0.015583 |
| Local projected exact prediction distance squared | 0.01933436 |
| Nonlinear projected exact prediction distance squared | 0.01933431 |

The nonlinear projected correlations are approximately
(0.8181503, 0.6196338, 0.0556378). The nearly identical local and nonlinear
results reproduce the original worked example without refitting to the noisy
data; the physical set is satisfied within the specified numerical tolerance.

### Collini smoke test (not a converged physics calculation)

Reusing the existing response solver with **reduced** truncation n=1, time
step 3 fs, scan step 15 fs, grid 21, joint R/NR/DQC weighting, produced a
numerically PSD covariance with minimum eigenvalue approximately
-2.6e-11 ps^-1 (original -9.2651 ps^-1; numerical roundoff at the boundary).
The residual-relative prediction distances were 0.428% (R), 0.422% (NR), and
0.421% (DQC); the joint RMS was about 0.424%. This validates the integration and
not the physics convergence. Use the default driver settings for the original
production-resolution family (n=3, dt=1.5 fs, scan step=3 fs, grid=91); refined
benchmark results remain documented separately in
[GRIP_DQC_workflow.md](GRIP_DQC_workflow.md). No experimental data or noise
covariance is being fitted in this case.

## Scientific direction

Treat GRIP as a technical component within the SAKE-DT software and
development notes, rather than a standalone paper result at this stage.
Its scientific value should be assessed with an independent measurement or a
model-discrimination problem: e.g. whether a proposed set of probes cannot be
explained by *any* physical generator in the candidate family, whether
additional waiting times close a weak direction, or whether a projected model
predicts genuinely new out-of-sample structure. A small projection cost is
not itself new physics.
