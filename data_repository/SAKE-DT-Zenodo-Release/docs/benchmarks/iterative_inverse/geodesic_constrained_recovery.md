# Geodesic-constrained route for synthetic inverse recovery

## Purpose and scope

This follow-up takes the endpoint recovered in the four-parameter synthetic
inverse benchmark and replaces the accepted SAKE update route with a discrete
minimum-energy geodesic between the same initial model and the same recovered
endpoint. The endpoint, noisy target, frequency grid, waiting times, spectrum
definition, and endpoint residual are unchanged. The earlier SAKE path remains
shown as the optimizer's route for comparison.

This is a **geodesic route comparison after endpoint recovery**. It does not
yet constrain the endpoint optimizer itself to move only along a geodesic
family. Parallel transport of the pathway frames is evaluated on the
geodesic route. This directly tests the geometric claim that PT follows a
chosen path and should be distinguished from the method that chooses the path.

## Physical metric

The four controls are the dimensionless scaled displacements
`q=(q_J,q_k,q_phi1,q_phi2)` from the baseline parameter vector. The metric is
the pullback of a Euclidean metric on the physical generator embedding

```text
Phi(q) = [ H(q)/omega_ref, C_1(q)/sqrt(omega_ref), ..., C_m(q)/sqrt(omega_ref) ],
G_munu(q) = Re[(d_mu Phi)^dagger (d_nu Phi)],
```

where `H` is the full SU(2) x SU(2) dimer Hamiltonian and the `C_i` are the
repository's square-root Lindblad collapse operators: fixed local relaxation,
the two detailed-balance transfer jumps, and local site-dephasing jumps
`sqrt(gamma_phi,i) P_i` (with the existing double-manifold extension). The
reference frequency is the mean site transition frequency, 1.09 in this case.
This normalization makes every embedding coordinate dimensionless and gives
the scaled controls a dimensionless metric. The metric represents distance
between the Hamiltonian and physical noise amplitudes; it does not depend on
waiting time or the data-noise covariance.

Metric choice matters. A first diagnostic using the assembled Liouvillian
coordinates produced an exactly constant metric here: the generator is affine
in these controls and the stationary state is fixed by the ground-state
relaxation. Its geodesic was therefore the coordinate-straight line. The
reported route instead uses the model's physical Hamiltonian-plus-collapse
operator embedding, consistent with the existing three-control geometry
backend. The square-root rates make that metric state dependent. It gives a
nonzero, though modest, curvature. This representation is a modeling choice;
the result must not be described as metric-independent.

## Numerical method

`Liouville_geodesics.solve_discrete_geodesic` minimizes the midpoint discrete
energy over interior vertices, with endpoints fixed and the original physical
parameter bounds enforced. Eleven vertices were used for the principal run.
The objective is initialized from the coordinate-straight path. An independent
21-vertex run checks discretization stability. At every geodesic vertex,
combined complex RP+NRP spectra are directly evaluated at `t2=(0.2,1,4)`.
RP and NRP pathway-frame stacks are also parallel transported along this same
geodesic, and rank, conditioning, and principal-angle diagnostics are saved.

The source inverse benchmark is the `mixed_opposed` noisy run in
`publication_artifacts/final_production_run/results/inverse_recovery_n17/`: 17 by 17
frequency grid, 0.2% complex Gaussian noise, seed `20261207`, and nine accepted
SAKE updates. The recovered endpoint—not the exact truth—is used as the fixed
geodesic endpoint, matching the practical inverse-recovery setting.

## Results

- Discrete energy (11 vertices): `1.1409908e-3`; coordinate-straight energy:
  `1.1467288e-3`, a `0.5004%` reduction.
- The maximum deviation from the straight route is `0.00980` in scaled
  `q_gamma_phi1`; corresponding deviations are `0.00756` in `q_k`, `0.00424`
  in `q_gamma_phi2`, and negligible in `q_J`.
- At 21 vertices, the energy reduction is `0.5055%`; maximum coordinate
  deviations agree to better than `2e-5` in scaled controls. The small change
  in the discrete energy is consistent with midpoint quadrature and mesh
  refinement.
- The endpoint relative complex residual remains `0.2746%`, exactly the
  recovered direct-model residual. The path merely changes how that endpoint
  is connected to the initial model.
- All RP/NRP frames retained full column rank along the sampled geodesic, as
  did adjacent overlaps. The maximum principal angle was about `0.0226 rad`.
- For this endpoint and chosen metric the geodesic is only mildly curved. The
  spectral residual along it is close to the straight-route residual. This is
  a null/weak result on path curvature, not evidence that geodesic-constrained
  endpoint search will always resemble the SAKE optimizer route.

## Reproduction

```bash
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

The first command writes a JSON diagnostics record and compressed NPZ arrays
including the path, direct spectra, metric conditioning, and transported
frames. The plotting script emits PDF, SVG, and PNG versions of Figure 9.

## Interpretation and next step

The geodesic supplies a principled shortest physical-model route for parallel
transport, but it does not by itself improve parameter estimation or reduce
the spectrum residual. Here the chosen metric yields a small departure from a
straight line. A stronger test is to compare endpoint recovery when the
optimizer is constrained to a one-dimensional arc-length parameter along this
geodesic versus unrestricted SAKE trust-region updates, including multiple
initial guesses and noise seeds. That would test whether the geodesic is useful
as an inverse-search constraint rather than merely as a post-fit path choice.
