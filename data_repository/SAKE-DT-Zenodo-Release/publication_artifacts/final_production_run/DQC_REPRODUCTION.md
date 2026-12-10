# DQC site-noise correlation recovery

This benchmark supports Results II and the joint-fit trajectory figure in
*Sensitivity and Geodesic Transport for Inverse Recovery in Nonlinear
Exciton-Dimer Spectroscopy*. It uses synthetic complex responses from a
four-state exciton dimer.

## Reproduce the calculation

Run the following from the extracted archive root or the Duhamel_Transport
checkout. The pinned versions were verified with Python 3.13.5 on macOS arm64.
CPU execution is sufficient.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r publication_artifacts/final_production_run/requirements-dqc.txt

run=publication_artifacts/final_production_run
python "$run/run_dqc_correlation_recovery.py" "$run/results/dqc_correlation_recovery.json"
python "$run/plot_dqc_correlation_recovery.py" --joint-only
python "$run/plot_dqc_correlation_recovery.py"
~~~

The two plotting commands use only the archived JSON and NPZ and can run
before regenerating the fit. The first renders the paper panel and the
second renders the three-panel diagnostic. The simulation command
replaces the JSON and NPZ at the supplied output stem. To preserve
the reference files, run it with a different output path. Small
differences in the final digits and the number of steps close to
convergence can occur across numerical libraries.

## Model and fitting protocol

The basis is |00⟩, |10⟩, |01⟩, |11⟩. Site dephasing acts through
occupation operators n₁ and n₂ with covariance matrix
K = γ [[1, ξ], [ξ, 1]]. The generator adds
−½ Σᵢⱼ Kᵢⱼ [nᵢ,[nⱼ,ρ]] to the fixed exciton Hamiltonian and relaxation
channels. All rates and frequencies are in units of the first site's
transition frequency. Fixed parameters, resolvent broadening, fit bounds,
initial point, and seeds are stored in the JSON. Fit coordinates are
q = (γ/0.02, ξ).

The linear observable is a first-order ground-to-one-exciton response.
The DQC observable is the coherent sum of the signed third-order
+k₁+k₂−k₃ pathways, Fourier transformed in all three intervals. The
joint inverse problem stacks the independent linear and DQC residual
vectors. For each sector, squared residuals are divided by the squared
norm of the observed complex spectrum. The joint residual displayed
in the figure is 100 times the square root of the mean of the two
normalized squared residuals.

SAKE uses recentered third-order Duhamel resolvent charts in q.
SAKE-DT uses the same order and direct residual check, with local steps
in common and differential jump amplitudes
√[(γ/0.02)(1+ξ)] and √[(γ/0.02)(1−ξ)]. The independently computed
17-vertex fixed-endpoint pathway transport is a reconstruction
diagnostic. It is distinct from the accepted optimizer paths in the
figure. Reported Jacobian singular values use q coordinates and the
same sector normalization as the fits.

The three targets have γ = 0.026 and ξ = 0.60, −0.55, or 0.00.
Each is fit without noise and with one independent complex Gaussian
noise draw at 1% expected RMS relative to each sector. Known background
parameters and relative complex signal amplitudes are fixed, so this is
an in-model recovery benchmark. In linear-only fits ξ is an exact
null direction. DQC alone resolves both variables here, and adding the
separate linear observable improves conditioning.

## Data layout

- **JSON**. Rows are ordered by target (0.60, −0.55, 0), then by noise
  level (0, 0.01). Each row gives true q, noise level and seed, fitted q,
  residual norms, singular values, iteration counts, and accepted
  iterates for SAKE and SAKE-DT. The first path vertex is the starting
  point. The fixed-endpoint record gives reconstruction and frame
  diagnostics. The top-level landscape_case identifies the row in the
  trajectory figure.
- **NPZ**. Exact and observed arrays are aligned with JSON rows. Linear
  arrays have shape (6, 61). DQC arrays have shape (6, 369) and reshape
  to (6, 3, 41, 3) in C order with sample axes (ω₃, Ω₂, ω₁). Absolute
  frequency axes are provided. The residual maps are indexed by
  (landscape_xi, landscape_gamma) with linear residuals stored as a
  one-dimensional gamma slice because they are independent of ξ.
  Load with NumPy using allow_pickle=False.
- **Figure files**. The joint-fit PDF and PNG show the positive-correlation
  noisy case. Circles and squares mark accepted updates. The star marks
  the known synthetic truth.
- **Source**. The archive includes the simulation and plotting drivers,
  their numerical modules, and CC BY 4.0 license. Upstream numerical
  modules correspond to Duhamel_Transport base commit
  af01c18ff7a5ceb9118d7f56cef71f2f84251cac.
