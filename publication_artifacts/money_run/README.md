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
\(k_{12}\exp[+\beta(\omega_2-\omega_1)/2]\), respectively. Population decay rates, site energies, \(\Delta_B\), dipoles, ESA scale, and inverse temperature are fixed to the values in `publication_artifacts/money_run/test_cases.json`.

The shared controls are \((J_{12},k_{12},\gamma_{\phi,1},\gamma_{\phi,2})\), expressed as scaled displacements from the single reference point in that manifest. Nine deterministic cases span reference, signed single-control perturbations, and mixed perturbations. Each is evaluated at \(t_2=0.2,1,4\), on the same RP, NRP, and combined complex spectrum grid (101 × 101 pixels in the publication run).

## What the methods mean

- **Autodiff SAKE** forms first-, second-, and third-order Duhamel transport coefficient maps from the reference pathway basis. Its spectral predictions are compared with direct target-model complex spectra. Reported error separates total spectrum error from the pathway-basis projection floor.
- **Parallel transport (PT)** transports the gauge-aligned pathway frame along the same straight route in the scaled four-control space. It reports refinement, subspace rotation, frame conditioning, and Gram/unitarity diagnostics. PT is a pathway-frame geometry calculation; it is **not** treated as a spectrum predictor.
- **Timing** retains raw repeated samples. The plot shows medians with interquartile ranges only for repeated SAKE predictions and PT map compositions when at least two samples exist. Cold single-shot derivative/chart/frame setup times are marked or summarized without uncertainty bars. The measured stages have different outputs and should not be read as a direct speed contest between equivalent algorithms.
- **Dense-grid evaluation** reuses the same Liouvillian, waiting-time propagator, and one-frequency resolvents across pixels. This is algebraically identical to pointwise pathway evaluation; a 4 × 4 RP/NRP comparison gave zero maximum absolute difference for both complex signals and weighted pathway states. The run record stores hashes of the shared numerical implementation files alongside the benchmark driver and manifest.

## Reproduction

From the repository root, generate the full benchmark data:

```bash
MPLCONFIGDIR=/tmp/mpl-money-run python publication_artifacts/money_run/run_matched_benchmark.py \
  --manifest publication_artifacts/money_run/test_cases.json \
  --output-dir publication_artifacts/money_run/results/full_run
```

For an inexpensive pipeline smoke run (one case, reduced grid, no warmup, one timing repeat):

```bash
MPLCONFIGDIR=/tmp/mpl-money-run python publication_artifacts/money_run/run_matched_benchmark.py \
  --manifest publication_artifacts/money_run/test_cases.json \
  --case-ids reference --n-omega 4 --warmups 0 --repeats 1 \
  --output-dir publication_artifacts/money_run/results/smoke
```

After a complete run, build all figures in one command:

```bash
MPLCONFIGDIR=/tmp/mpl-money-run python publication_artifacts/money_run/generate_money_run_figures.py \
  --figure all \
  --results-dir publication_artifacts/money_run/results/full_run \
  --output-dir publication_artifacts/money_run/figures/full_run \
  --representative-case mixed_same_sign --waiting-time 1.0
```

Each final figure also has a dedicated production driver. These drivers call the shared, import-safe plotting implementation above and accept the same results/output and representative-case options:

```bash
MPLCONFIGDIR=/tmp/mpl-money-run python publication_artifacts/money_run/generate_figure_1_sake_convergence.py \
  --results-dir publication_artifacts/money_run/results/full_run --output-dir publication_artifacts/money_run/figures/full_run
MPLCONFIGDIR=/tmp/mpl-money-run python publication_artifacts/money_run/generate_figure_1b_sake_internal_convergence.py \
  --results-dir publication_artifacts/money_run/results/full_run --output-dir publication_artifacts/money_run/figures/full_run
MPLCONFIGDIR=/tmp/mpl-money-run python publication_artifacts/money_run/generate_figure_2_parallel_transport.py \
  --results-dir publication_artifacts/money_run/results/full_run --output-dir publication_artifacts/money_run/figures/full_run \
  --waiting-time 1.0
MPLCONFIGDIR=/tmp/mpl-money-run python publication_artifacts/money_run/generate_figure_3_timing.py \
  --results-dir publication_artifacts/money_run/results/full_run --output-dir publication_artifacts/money_run/figures/full_run \
  --waiting-time 1.0
MPLCONFIGDIR=/tmp/mpl-money-run python publication_artifacts/money_run/generate_figure_4_complex_spectrum.py \
  --results-dir publication_artifacts/money_run/results/full_run --output-dir publication_artifacts/money_run/figures/full_run \
  --representative-case mixed_same_sign --waiting-time 1.0
```

The figure driver writes five figures as PDF, SVG, and 360-dpi PNG, plus `figure_provenance.json` with source-file hashes. Outputs are:

- `figure1_sake_order_convergence`: total order-1/2/3 SAKE spectrum errors and projection floor across cases and waiting times.
- `figure1b_sake_internal_convergence`: transport-map and pathway-state errors, shown separately because spectral projection and truncation errors may partially cancel.
- `figure2_parallel_transport_refinement`: PT frame-map convergence, principal angles, frame conditioning, and numerical preservation.
- `figure3_timing_comparison`: repeated online timings and measured setup stages, with uncertainty only from actual repeats.
- `figure4_representative_complex_spectrum`: direct and order-3 SAKE real/imaginary spectra and residuals for one named case and waiting time.

The benchmark writes `money_run_results.json`, `money_run_results.csv`, and `money_run_arrays.npz` under the selected results directory. `progress.json` and a compressed checkpoint are updated after each case and waiting-time slice so an interrupted run can be resumed by the benchmark driver. Use only `status: complete` results for final figures.

## Interpretation limits

The plotted spectral errors are deterministic truncation and basis-representation errors, not experimental uncertainty. Timing intervals describe repeated wall-time variation on the recorded machine, not scientific confidence intervals; the driver only draws IQR bars when at least two repeats are present. PT diagnostics depend on the selected pathway stage, frequency grid, inner product, pathway ordering, and straight route specified in the manifest. Any route/frame result should be reported with those conventions. The figures compare methods on matched cases while preserving their different mathematical outputs.
