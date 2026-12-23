# GRIP worked example: from complex spectra to a physical generator

This is a **fully synthetic, standalone tutorial**, not a model of a particular
experimental data set. It uses three resolved complex coherence readouts of a
four-level system (ground 0 and excited states 1, 3, f). The dephasing generator
has fixed, equal ground-referenced variances and three variable correlations.
No experimental files, laser profiles, or large simulation libraries are needed.

## Run the example

From this directory, using Python 3.10 or newer:

```bash
python -m pip install numpy scipy matplotlib
python grip_worked_example.py
python -m unittest -v test_worked_example.py
```

The first command is only necessary if the packages are not installed.
A typical run takes a few seconds. For an interactive walkthrough, open
`grip_walkthrough.ipynb` in Jupyter and run the cells in order. The script reads the included
`synthetic_spectra.csv` and `synthetic_metadata.json`. It writes a
machine-readable `outputs/summary.json`, `outputs/predictions.npz`, and a
PDF/PNG of the data and repaired spectra. To use different locations:

```bash
python grip_worked_example.py --data /path/to/data.csv \
  --metadata /path/to/metadata.json --out /path/to/output
```

To regenerate the exact synthetic input (this explicitly overwrites the chosen
input paths), run `python grip_worked_example.py --generate-only`. Numerical
values are expected to agree across versions within floating-point tolerance.
Tested with NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8.

## 1. Data and model

CSV columns:

| Column | Meaning |
|---|---|
| channel | 13, 1f, 3f (fixed correlation order) |
| detuning_ps_inv | angular-frequency offset from that coherence's resonance, ps^-1 |
| real, imag | measured-like complex spectral quadratures |
| sigma_real, sigma_imag | known standard deviation of each quadrature |

There are 101 detunings per channel, all on the same -100 to 100 ps^-1 grid.
The file contains 303 complex samples. For convenience, this tutorial uses
independent Gaussian noise; each quadrature has standard deviation 0.012.
The metadata specifies the known amplitudes (2.4, 30, 0.45), common variance
v = 40 ps^-1, and individual correlation bounds (-0.99, 0.99).
The ground-referenced covariance is C=vR, where R is the 3x3 correlation
matrix with unit diagonal and off-diagonal coordinates x=(a,b,c)=(r13,r1f,r3f).
The fixed amplitudes create a strongly/weakly observable set of coherence
channels; the linewidth is gamma_k=v(1-x_k), and the causal line shape is
S_k(w)=A_k/(gamma_k-iw). The model deliberately allows an isolated-line
interpretation and does not include finite pulses, overlapping peaks, or
population relaxation.

Generation truth: (a,b)=(0.82,0.62) and
c=ab-sqrt((1-a^2)(1-b^2))=0.0593225457; this intentionally rank-two PSD truth
illustrates how finite noise can push a fitted covariance outside the physical
set. The fixed seed is 20261223. **The truth is not used when fitting or
projecting.**

## 2. Invert the measurements without the collective physical constraint

`Problem.fit()` minimizes the sum of squared, whitened real and imaginary
residuals to the observed CSV data, with individual parameter bounds only.
This yields xhat about (0.818161,0.619634,0.030634). Although reduced chi-square
is 0.9879 (595.7198 / 603), the smallest eigenvalue of R is -0.0117168.
All individual coherence rates are positive; their combined covariance is
not PSD. This is a consistency check within the specified diagonal-noise
Markovian model, not a general diagnostic of arbitrary quantum dynamics.

## 3. Compute the response geometry

`Problem.jac(xhat)` computes the analytic Jacobian of the whitened spectrum.
The unwhitened derivative in channel k is
dS_k/dx_k = v A_k/(gamma_k-iw)^2. All cross derivatives vanish because the
three readouts are resolved in this toy model. With real parameters and an
arbitrary complex response, use a real stack of the real and imaginary
Jacobian quadratures after whitening, then G=Jw.T @ Jw. Here G is diagonal
with entries approximately (130605, 2226855, 29.6963). More general coupled
spectra have non-diagonal G. The eigenvalue condition number is about 74988.

## 4. Project the unconstrained prediction, not the raw data

PSD is equivalent to pairwise bounds plus
h(x)=1+2abc-a^2-b^2-c^2 >= 0. Use the same feasible set for all repairs.

* **Frobenius:** minimize ||x-xhat||^2; for this fixed equal diagonal this
  is equivalent up to a constant to squared Frobenius distance of C.
* **Local GRIP:** minimize (x-xhat)^T G (x-xhat).
* **Nonlinear GRIP:** minimize the exact squared whitened response difference
  D^2=||W^{1/2}[S(x)-S(xhat)]||^2.

`Problem.repair()` uses SLSQP with analytic gradients; the feasible
Frobenius result initializes local GRIP which initializes exact GRIP.
The local form is a Gauss-Newton approximation to the response objective,
not a guarantee of global optimality for a general nonlinear model.

## 5. Recompute spectra and check agreement with DATA

| Candidate | (a,b,c) | min eig(R) | squared response cost D^2 | increase in data chi-square |
|---|---|---:|---:|---:|
| Unconstrained | (.818161,.619634,.030634) | -.011717 | 0 | 0 |
| Frobenius | (.810460,.613919,.035149) | ~0 | 78.3994 | 78.3824 |
| Local GRIP | (.818151,.619634,.055639) | ~0 | .0193344 | .0155827 |
| Nonlinear GRIP | (.818150,.619634,.055638) | ~0 | .0193343 | .0155830 |
| Direct constrained data fit | (.818152,.619634,.055641) | ~0 | .0193348 | .0155825 |

D^2 is not the change in data chi-square in general. The latter also includes
the cross term with the unconstrained fit residual. Direct constrained
data fitting (optional comparison in the code) minimizes data chi-square,
whereas GRIP measures how far one must move the fitted prediction to find an
admissible description. They happen to be close in this example.
All spectra are recomputed with the exact forward model; no candidate-specific
intensity or phase normalization is performed. The plot displays the real
parts; the fit and reported costs use both quadratures. Its top panels have
different vertical scales for visibility, but all candidates within a channel
share a common scale. The bottom panels share a noise-unit scale.

The numerical PSD boundary is checked by eigenvalues. The analytic whitened
Jacobian agrees with central differences to relative error below 1e-8.
The physical repair moves the weakly constrained c coordinate while leaving
the better-resolved a and b essentially unchanged. This does not identify the
true covariance uniquely. The chosen truth is deliberately on a boundary;
a formal hypothesis test needs boundary-aware statistics and a suitable
experimental noise model.

## 6. Generalize to your own measurements

Replace the toy forward map by your solver, its response derivatives, and a
data reader matching the measured frequency/time/phase channels. Use the
appropriate whitened residual (full measurement noise covariance if known),
allow fitted nuisance parameters where needed, and enforce the physical
constraints appropriate to that generator. Do not equate phenomenological
peak width directly to a pure-dephasing rate in a finite-pulse experiment
without modeling relaxation and lineshape effects. Recompute the exact
spectra at the repair, inspect the residual to the measured data, and, if
possible, predict a separately acquired spectrum not included in the fit.

For finite-pulse examples, see `../../docs/GRIP_DQC_workflow.md`.
The manuscript and development notes provide the derivation and physical caveats.
