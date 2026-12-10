# Matched dimer transport figures

This figure set compares autodiff SAKE predictions and parallel transport of the same Liouville response-pathway frames for a four-level (SU(2)\times SU(2)) exciton dimer. It is intended as a reproducible talk/paper benchmark. The publication grid is 101 points per frequency axis; reduced-grid runs are pipeline checks only. Figures are generated from the completed machine-readable run; they do not rerun the model.

## Model and cases

The site-product basis is \(\{|00\rangle,|10\rangle,|01\rangle,|11\rangle\}\). The Hamiltonian is

\[
H=\omega_1|10\rangle\langle10|+\omega_2|01\rangle\langle01|
 +(\omega_1+\omega_2+\Delta_B)|11\rangle\langle11|
 +J_{12}(|10\rangle\langle01|+|01\rangle\langle10|),
\]

where \(\Delta_B\) is the biexciton anharmonicity. Independent local dephasing uses

\[
L_{\phi,1}=\sqrt{\gamma_{\phi,1}}(P_{10}+P_{11}),\qquad
L_{\phi,2}=\sqrt{\gamma_{\phi,2}}(P_{01}+P_{11}).
\]

Incoherent intersite relaxation is represented by jumps \(|10\rangle\to|01\rangle\) and \(|01\rangle\to|10\rangle\), with rates
\(k_{12}\exp[-\beta(\omega_2-\omega_1)/2]\) and
\(k_{12}\exp[+\beta(\omega_2-\omega_1)/2]\), respectively. Their ratio
obeys pairwise detailed balance for the uncoupled site energies,
\(k_{1\to2}/k_{2\to1}=\exp[-\beta(\omega_2-\omega_1)]\). Because the
Hamiltonian includes coherent coupling \(J_{12}\), these local jumps do not in
general enforce exact Gibbs detailed balance in the coupled exciton eigenbasis.
Population decay rates, site energies, \(\Delta_B\), dipoles, ESA scale, and
inverse temperature are fixed to the values in `publication_artifacts/final_production_run/test_cases.json`.

The shared controls are \((J_{12},k_{12},\gamma_{\phi,1},\gamma_{\phi,2})\), expressed as scaled displacements from the single reference point in that manifest. Nine deterministic cases span reference, signed single-control perturbations, and mixed perturbations. Each is evaluated at \(\tau_2=\omega_0t_2=0.2,1,4\), on the same RP, NRP, and combined complex spectrum grid (101 × 101 pixels in the publication run).

## What the methods mean

- **Autodiff SAKE** forms first-, second-, and third-order Duhamel transport coefficient maps from the reference pathway basis. Its spectral predictions are compared with direct target-model complex spectra. Reported error separates total spectrum error from the pathway-basis projection floor.
- **Parallel transport (PT)** transports the gauge-aligned pathway frame along the same straight route in the scaled four-control space. It reports refinement, subspace rotation, frame conditioning, and Gram/unitarity diagnostics. For Figure 4, its orthonormal-frame map is converted back to raw pathway coordinates using the positive frame factors before contraction with the reference RP/NRP signals. This coordinate conversion is required to compare the PT spectrum with the raw-coordinate SAKE reconstruction.
- **Timing** retains raw repeated samples. The plot shows medians with interquartile ranges only for repeated SAKE predictions and PT map compositions when at least two samples exist. Cold single-shot derivative/chart/frame setup times are marked or summarized without uncertainty bars. The measured stages have different outputs and should not be read as a direct speed contest between equivalent algorithms.
- **Dense-grid evaluation** reuses the same Liouvillian, waiting-time propagator, and one-frequency resolvents across pixels. This is algebraically identical to pointwise pathway evaluation; a 4 × 4 RP/NRP comparison gave zero maximum absolute difference for both complex signals and weighted pathway states. The run record stores hashes of the shared numerical implementation files alongside the benchmark driver and manifest.

The follow-on [four-parameter synthetic inverse-recovery pilot](../../docs/benchmarks/iterative_inverse/four_parameter_synthetic_recovery.md) starts from the baseline prediction, fits the mixed-opposed target with recentered SAKE charts and direct acceptance, and scores PT locally along the accepted updates. Its results and figures are saved under `results/inverse_recovery_n17` and `figures/inverse_recovery_n17`. The pilot's Figure 5 shared route remains an endpoint interpolation; the inverse-recovery plots are Figures 7 and 8.

## DQC correlation-recovery benchmark

The paper's Results II has a separate [reproduction guide](DQC_REPRODUCTION.md).
It documents the synthetic spectra, fits, accepted optimizer paths, and
archived figure inputs. The standalone distribution is packaged in
the repository's data availability directory.

## Reproduction

From the repository root, generate the full benchmark data:

```bash
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/run_matched_benchmark.py \
  --manifest publication_artifacts/final_production_run/test_cases.json \
  --output-dir publication_artifacts/final_production_run/results/full_run
```

For an inexpensive pipeline smoke run (one case, reduced grid, no warmup, one timing repeat):

```bash
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/run_matched_benchmark.py \
  --manifest publication_artifacts/final_production_run/test_cases.json \
  --case-ids reference --n-omega 4 --warmups 0 --repeats 1 \
  --output-dir publication_artifacts/final_production_run/results/smoke
```

After a complete run, build all figures in one command:

```bash
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/package_publication_results.py \
  --results-dir publication_artifacts/final_production_run/results/full_run \
  --output-dir publication_artifacts/final_production_run/results/publication_bundle
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/generate_money_run_figures.py \
  --figure all \
  --results-dir publication_artifacts/final_production_run/results/publication_bundle \
  --output-dir publication_artifacts/final_production_run/figures/full_run \
  --representative-case mixed_same_sign --waiting-time 1.0
```

The publication bundle retains the complete JSON benchmark (including all 27 case/wait records, raw timing samples, SAKE convergence, and PT diagnostics) and all numeric arrays used to audit or replot the spectra and transport maps. It omits only the large intermediate aligned PT frame stacks; these are not figure inputs and can be recomputed from the manifest and production driver. The full unfiltered NPZ remains beside the run output for local archival use.

The all-figure command above is the standard production command. For direct generation from the unfiltered run archive, use:

```bash
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/generate_money_run_figures.py \
  --figure all \
  --results-dir publication_artifacts/final_production_run/results/full_run \
  --output-dir publication_artifacts/final_production_run/figures/full_run \
  --representative-case mixed_same_sign --waiting-time 1.0
```

Each final figure also has a dedicated production driver. These drivers call the shared, import-safe plotting implementation above and accept the same results/output and representative-case options:

```bash
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/generate_figure_1_sake_convergence.py \
  --results-dir publication_artifacts/final_production_run/results/publication_bundle --output-dir publication_artifacts/final_production_run/figures/full_run
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/generate_figure_1b_sake_internal_convergence.py \
  --results-dir publication_artifacts/final_production_run/results/publication_bundle --output-dir publication_artifacts/final_production_run/figures/full_run
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/generate_figure_2_parallel_transport.py \
  --results-dir publication_artifacts/final_production_run/results/publication_bundle --output-dir publication_artifacts/final_production_run/figures/full_run \
  --waiting-time 1.0
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/generate_figure_3_timing.py \
  --results-dir publication_artifacts/final_production_run/results/publication_bundle --output-dir publication_artifacts/final_production_run/figures/full_run \
  --waiting-time 1.0
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/generate_figure_4_complex_spectrum.py \
  --results-dir publication_artifacts/final_production_run/results/publication_bundle --output-dir publication_artifacts/final_production_run/figures/full_run \
  --representative-case mixed_same_sign --waiting-time 1.0
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/generate_figure_5_parameter_trajectory.py \
  --results-dir publication_artifacts/final_production_run/results/publication_bundle --output-dir publication_artifacts/final_production_run/figures/full_run \
  --representative-case mixed_same_sign
MPLCONFIGDIR=/tmp/mpl-final-production-run python publication_artifacts/final_production_run/generate_figure_6_all_case_spectral_errors.py \
  --results-dir publication_artifacts/final_production_run/results/publication_bundle --output-dir publication_artifacts/final_production_run/figures/full_run
```

The seven matched-benchmark figure drivers write PDF, SVG, and 360-dpi PNG, plus `figure_provenance.json` with source-file hashes. Figures 4–6 also write compact NPZ numerical data; Figure 4 writes a JSON file with the two relative complex errors. Outputs are:

- `figure1_sake_order_convergence`: total order-1/2/3 SAKE spectrum errors and projection floor across cases and waiting times.
- `figure1b_sake_internal_convergence`: transport-map and pathway-state errors, shown separately because spectral projection and truncation errors may partially cancel.
- `figure2_parallel_transport_refinement`: PT frame-map convergence, principal angles, frame conditioning, and numerical preservation.
- `figure3_timing_comparison`: repeated online timings and measured setup stages, with uncertainty only from actual repeats.
- `figure4_representative_complex_spectrum`: a 3 × 3 synthetic-target/third-order-SAKE/refinement-8-PT grid with Re, Im, and magnitude columns for one named case and waiting time. The target is the direct synthetic experiment; PT and SAKE use the same reference signals and pathway selection. All rows share signed Re/Im and magnitude scales by component.
- `figure5_shared_parameter_route`: the prescribed straight interpolation from reference to target in each of the four physical controls. This is not a fitted or accepted-step SAKE parameter trajectory. PT subdivision nodes are marked; SAKE is marked at its endpoint because the third-order expansion does not trace a separate route.
- `figure6_all_case_spectral_errors`: matched relative complex spectral errors for third-order SAKE and refinement-8 PT over all nine cases and all three waiting times.
- `figure10_common_start_and_targets`: the common starting model and noisy synthetic targets on the finer 101 × 101 grid; its companion geodesic movie shows real and imaginary spectra at every saved route vertex.

The benchmark writes `money_run_results.json`, `money_run_results.csv`, and `money_run_arrays.npz` under the selected results directory. `progress.json` and a compressed checkpoint are updated after each case and waiting-time slice so an interrupted run can be resumed by the benchmark driver. Use only `status: complete` results for final figures.

## Common-start spectra and geodesic movie

`generate_figure_10_common_start_targets.py` creates an experimentalist-facing
2 × 2 view from direct complex spectra reevaluated on the 101 × 101 grid. Panel
A is the common reference model at the representative scaled waiting time
`tau2=omega0*t2=1`; panels B–D are the synthetic experimental target at
`tau2=0.2, 1, 4`, respectively. The uncoupled site-1 exciton frequency is the
reference (`omega0=1`), so the figure labels frequencies as `omega/omega0`,
waiting times as `tau2=omega0*t2`, and rates as `k/omega0` or
`gamma_phi/omega0`. The saved numerical spectra and parameter values are
unchanged; this is a relabeling into the model's dimensionless units. The
static panels show the absorptive real part of the
combined RP+NRP response, add complex Gaussian noise at 0.2% of the target RMS
with seed `20261207`, and use one signed color scale. The movie follows the
saved 11-vertex endpoint-fixed physical-metric geodesic at `tau2=1`, displaying
real and imaginary parts side by side and annotating each frame with route
progress and physical parameters. The GIF is always written; an MP4 is also
encoded when `ffmpeg` is available. A compact NPZ and JSON metadata file record
the plotted spectra, route, noise, grid, and metric.

The figure's 3 MB spectra cache and the rendered GIF/MP4 are local generated
outputs and are not tracked by Git. The checked-in production script, model
manifest, and inverse/geodesic inputs are sufficient to regenerate them; the
static PDF/PNG/SVG figure is retained in the repository.

Panels B--D are noisy synthetic observations, not experimental measurements.
Their complex spectra were generated on a 101-point frequency grid and
independently perturbed in their real and imaginary components with Gaussian
noise of standard deviation 0.2\% of the target complex RMS (seed 20261207).
The inverse fit reported in the paper instead uses the 17-point frequency grid
described in its numerical protocol; Figure 10 is a finer-grid visualization
of the same fixed model parameters and waiting times.

Reproduce the figure and movie from the repository root:

```bash
MPLCONFIGDIR=/tmp/mpl-final-production-run XDG_CACHE_HOME=/tmp/cache-final-production-run \
python publication_artifacts/final_production_run/generate_figure_10_common_start_targets.py \
  --n-omega 101 --reference-waiting-time 1.0 --movie-waiting-time 1.0 \
  --noise-fraction 0.002 --seed 20261207 \
  --output-dir publication_artifacts/final_production_run/figures/geodesic_spectral_evolution
```

The saved geodesic is only mildly curved for this recovered endpoint, and the
static comparison shows waiting-time evolution as well as the difference from
the common starting prediction. The movie visualizes direct model spectra
reevaluated at geodesic vertices; it is not a parallel-transport reconstruction
and it does not interpolate spectra between them.

The two paper-explainer figures are regenerated with the commands below.
Figure 11 is authored directly in the included, hand-editable TikZ source; its
energy levels share horizontal rows and its complex-conjugate double-sided
pathways run upward in time to the conventional left-going emitted signal.
The ket and bra tracks are closely spaced and paired by dashed state
connectors. The energy diagram labels the excitons as `omega_-` and `omega_+`
and the biexciton as `omega1 + omega2 + U`; the exact one-exciton eigenvalue
expressions are given in the manuscript text. It labels energies in
`E/(hbar*omega0)` and intervals as `tau_j=omega0*t_j`:

```bash
MPLCONFIGDIR=/tmp/mpl-final-production-run XDG_CACHE_HOME=/tmp/cache-final-production-run \
python publication_artifacts/final_production_run/generate_figure_11_dimer_pathways.py
MPLCONFIGDIR=/tmp/mpl-final-production-run XDG_CACHE_HOME=/tmp/cache-final-production-run \
python publication_artifacts/final_production_run/generate_figure_12_spectral_geometry_workflow.py
```

## Results from the 101 × 101 run

The completed run covers all nine cases at all three waiting times. At the reference point, direct spectra and order-1/2/3 SAKE spectra agree to floating-point precision (relative complex error below (7\times10^{-15})). Away from the reference, the dominant error is often the fixed three-channel pathway-basis projection floor, rather than the Taylor/Duhamel truncation. The table gives the range across (t_2=0.2,1,4); both quantities are relative complex (L^2) errors.

| Case | Projection floor | Order-3 error vs projected target |
|---|---:|---:|
| (J_{12}) increased | 13.78–14.04% | 0.0540–0.0546% |
| (J_{12}) decreased | 13.84–14.00% | 0.0539–0.0544% |
| Transfer increased | 5.22–5.28% | 0.0010–0.0013% |
| Transfer decreased | 4.17–4.21% | 0.0003–0.0004% |
| Site 1 dephasing increased | 2.39–2.55% | 0.0001% |
| Site 2 dephasing increased | 5.57–5.71% | 0.0011–0.0013% |
| Mixed, same sign | 10.18–10.31% | 0.0129–0.0133% |
| Mixed, opposed | 15.61–16.30% | 0.0712–0.0745% |

The (J_{12}) and mixed-opposed cases are least representable in the reference pathway span. Increasing SAKE order reduces the truncation error substantially, but does not remove that span limit. This is why the total spectral error and projection floor are plotted separately. PT local unitarity error stayed below (2.8\times10^{-15}), and cumulative Gram error below (2.0\times10^{-14}) across all endpoints and refinements.

The matched PT spectrum converts the saved refinement-8 polar-frame map back to raw pathway coordinates before applying the same reference-signal contraction as SAKE. The conversion uses the positive frame factors $H_0$ and $H_t$ from the raw frames $F=QH$, giving the endpoint coefficient map $A=H_0^{-1}T_{PT}^{\dagger}H_t$. Across the 24 non-reference case/waiting-time comparisons, median relative complex error was 7.94% for SAKE order 3 and 7.86% for PT; PT had lower error in 12 of 24 comparisons. For the representative mixed case at $t_2=1$, the errors are 10.31% and 10.13%, respectively. At the reference point both reproduce the reference to floating-point precision. These results compare this fixed third-order expansion with this finite-step PT reconstruction; they do not establish a universal ranking of the methods.

For this machine, median direct target evaluation was 2.39 s per case/waiting-time slice, while order-3 SAKE evaluation after chart setup was 0.117 ms. The six 101-grid SAKE chart builds took 157–163 s each. These timings have different amortization and outputs: the online SAKE number excludes chart setup, and PT timings measure frame construction/map composition rather than spectrum prediction. The run used Python 3.13.5, NumPy 2.1.3, JAX 0.11.0 on macOS arm64.

## Interpretation limits

The plotted spectral errors are deterministic truncation and basis-representation errors, not experimental uncertainty. Timing intervals describe repeated wall-time variation on the recorded machine, not scientific confidence intervals; the driver only draws IQR bars when at least two repeats are present. PT diagnostics and its spectral contraction depend on the selected pathway stage, frequency grid, inner product, pathway ordering, endpoint contraction, refinement, and straight route specified in the manifest. This benchmark did not run an inverse optimizer: Figure 5 is only the prescribed endpoint interpolation. The SAKE paper's curved parameter trajectories require plotting accepted optimizer iterates; the common-start Liouville/pathway weight evolution requires plotting the coefficient matrices relative to the initial response basis. Neither is represented by Figure 5.
