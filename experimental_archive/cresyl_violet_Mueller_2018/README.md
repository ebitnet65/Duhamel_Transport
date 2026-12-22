# Mueller et al. (2018): cresyl violet in ethanol — forward model and PSD check

22 December 2026; preliminary independent numerical reproduction for SAKE-DT.
Source: S. Mueller et al., *J. Phys. Chem. Lett.* **9**, 1964–1969 (2018),
[DOI 10.1021/acs.jpclett.8b00541](https://doi.org/10.1021/acs.jpclett.8b00541).
Main Fig. 1, Fig. 2 and Methods Eq. (1), printed p. 1968; SI Sections S2 and S3.
The original paper and SI are archived in
`../literature_survey/documents/242352b190cb5f30/{papers,supporting_information}/`.
No raw experimental arrays have been received or fitted.

## Crucial rate-convention distinction

For independent unit-amplitude Hermitian diagonal Lindblad operators
(L_{mn}=P_m-P_n), the stated coefficient in Eq. (1) is (1/T^d_{mn}).
For each pair of state labels (i,j), the actual aggregate pure coherence
decay rate is
```
Gamma_ij = (1/2) sum_mn (v_mn,i - v_mn,j)^2 / T^d_mn
C = sum_mn (v_mn - v_mn,g)(v_mn - v_mn,g)^T / T^d_mn
Gamma_ij = (C_ii + C_jj - 2 C_ij)/2
```
where the ground state is removed from the covariance coordinates and
(v_{mn}) is the diagonal of (L_{mn}). Thus this is a Gram matrix and
automatically PSD. One jump contributes (2/T) to its own coherence and
(1/(2T)) to coherences with just one of the states. The sum of these
contributions is not generally (1/T^d_{mn}) for a particular coherence.

This discovery supersedes the initial audit's conditional rate interpretation.
It is **not** a positivity violation in the published model.

## Three models compared

1. Literal published construction: use all 11 reported dephasing jumps as
   specified, use no extra jumps for unreported pairs. Ground-referenced
   covariance eigenvalues (ps^-1) = 36.569, 44.567, 70.232, 243.709, 1129.922.
   PSD enforcement is the identity. No spectral change is required.
2. Counterfactual total-rate interpretation: set each reported individual
   pure-coherence decay rate equal to 1/T, rather than using the jump
   construction. Four missing pair rates are provisionally set to 12.5 ps^-1.
   Their values are not obtained from the paper. Matrix minimum eigenvalue
   -65.167 ps^-1; even the e,f principal block alone is indefinite:
   [[200,100],[100,25]] ps^-1. rho_ef=1.4142.
3. Counterfactual PSD-constrained model: solve convex weighted nearest-PSD
   covariance problem with ground-to-state rates fixed (fixed diagonal).
   Objective: squared differences from all off-diagonal target rates;
   reported entries have weight 1, unreported entries weight 0.01.
   ADMM converges to a PSD boundary (two numerically zero eigenvalues,
   remaining eigenvalues 16.214, 24.792, 258.994 ps^-1).
   rho_ef=0.999967. This is only one possible repair, not a fit to experiment.

| Model | Gamma_ge | Gamma_gf | Gamma_ef | rho_ef |
|---|---:|---:|---:|---:|
| Literal | 287.50 | 106.25 | 143.75 | 0.71520 |
| Total-rate non-PSD | 100.00 | 12.50 | 12.50 | 1.41421 |
| Total-rate PSD | 100.00 | 12.50 | 41.79 | 0.99997 |

Rates are ps^-1 and exclude population decay. These are ladder-state
energy-gap correlations, NOT correlations of two additive excitons. In
particular there is no independent physical basis here for treating
the vibronic e' and e as two separate sites.

For the e,f principal block alone, holding Gamma_ge and Gamma_gf fixed,
PSD demands Gamma_ef >= (sqrt(Gamma_ge)-sqrt(Gamma_gf))^2 = 41.7893 ps^-1.
The global repair is close to that bound. Other pair rates also change.

## Forward simulation

All models use identical state energies (g, erel, e, e', f, f'):
0, 2.020, 2.058, 2.203, 4.237, 4.382 eV; shifts Delta=121 meV.
Dipole amplitudes g-e=1, g-e'=0.72, e-f=e'-f'=2, remaining zero.
All eight SI S3 population jumps are included. erel lifetime 3.2 ns;
fluorescence is integrated throughout and after the pulses. Backward
population propagation gives exact fluorescence yield weights
[g, erel, e, e', f, f'] = [0, 1, 1, 1, 0.5, 0.5].
A phase-selected, fourth-order rotating-wave density-matrix hierarchy
integrates all allowed time orderings (including overlapping pulses).
Harmonics: 2Q=(2,-1,-1); 1Q-2Q=(1,1,-2). The delayed envelope is propagated
in the frame centered at 2.138 eV and the axes restored following the 2Q
or 1Q coherence order. Delays 0:3:90 fs, RK4 dt=0.75 fs; 256x256 FFT with
trapezoidal endpoints, no added window. Zero padding interpolates, not
improves physical spectral resolution. Field strength factored out as
response coefficient at fourth order rather than guessing E-field
normalization from the reported 0.015 coupling. Higher-order excitation,
pulse chirp and exact published phasing/processing are not independently
verified.

Two approximate excitation profiles:
- Super-Gaussian intensity, exponent 4, FWHM 0.22 eV, symmetric about
  2.138 eV; approximate, not the authors' exact fitted values.
- Digitized gray laser profile in Fig. 1d from PDF page 2 rendered at
  1250 x 1636 px; extraction from gray pixels, median filter 3 pixels,
  subtraction of 2% background and renormalization, restriction to
  visible band. CSV records relative intensity. Used square-root
  amplitude and flat spectral phase; this is figure digitization NOT
  original measured instrumental data. Digitized profile has weak long
  tails; primary comparison uses +/-144 fs pulse support.

## Results

The published literal jump model gives broad negative real-valued
features, a dominant high-energy magnitude peak and lower-energy
shoulder/feature. The digitized profile gives a more evident lower
feature near 2.1 eV (main Fig. 2 reports 2.089 and 2.195 eV in experiment).
It reproduces the broad qualitative pattern, not an exact numerical
replication of their experimental or original calculated contours.
The largest magnitude peak in the digitized literal model is
(2Q,1Q)=(4.378,2.186) eV for 2Q and (4.384,2.208) eV for 1Q-2Q.
Peak sampling is on a zero-padded frequency grid, not measurement precision.

Relative complex spectral L2 difference from PSD repair computed over
2Q energies 4.0–4.6 eV, 1Q energies 1.95–2.35 eV, on identical scales:

| Field | 2Q | 1Q-2Q |
|---|---:|---:|
| Super-Gaussian | 5.03% | 2.24% |
| Digitized laser, +/-144 fs | 4.46% | 2.68% |

With digitized input, changes to the peak amplitude are +0.29% and
+0.30%. Largest magnitude peak does not move on our grid. Differences
are localized near weaker 2Q features, not the dominant peak. This is a
modest sensitivity despite a large change to Gamma_ef. Interference,
relaxation branches and both detection geometries are relevant; it is
not an experimentally determined uncertainty. The literal model shares
neither the covariance diagonal nor the effective rates of the
counterfactual model, so their large spectral differences are **not**
attributable solely to imposing PSD.

Tests: direct Lindblad dissipator rates agree with covariance-derived
rates, population trace conserved, yields correct; halving RK4 step
changes super-Gaussian complex time traces by <0.00083% relative L2.
Increasing digitized pulse support from +/-72 to +/-144 fs changes
time traces by ~0.8–1.1%, while PSD spectral differences change by
<0.02 percentage points. This is a sensitivity test, not exact
instrument calibration. See validation.txt.

## Reproduce

Python 3 with NumPy, SciPy, Numba, Matplotlib and Pillow;
tested using /opt/anaconda3/bin/python.
```sh
cd analysis
python reproduce_mueller.py
python reproduce_mueller.py --dt .375 --tag _fine
python reproduce_mueller.py --digitized --tag _digitized
python reproduce_mueller.py --digitized --pad 144 --tag _digitized_long
python plot_mueller.py
python plot_mueller.py --tag _digitized_long
python validate_mueller.py
```
Laser digitization is reproducible from the calibrated page PNG using
`digitize_laser.py page2.png` (see script for pixel calibration).
All arrays are in `data/processed`, including the full complex time
responses, Fourier grids, covariance/rate matrices, JSON and figures.
They are local generated outputs; the source papers, digitized figure
data and derived arrays are not authorized for public redistribution.

## Next steps / author request

Ask Tobias Brixner and Stefan Mueller for the actual complex 2Q,
1Q–2Q and available 1Q signals on their unprocessed delay grids, or
the 16 phase-cycle fluorescence shots (+ repeats/noise). Request
numerical laser intensity versus frequency/energy and spectral phase,
field normalization, exact coherence-time Fourier convention, windows,
phasing, and the Matlab forward-model code. Specifically ask how
T^d_mn was implemented: dissipator weight in Eq. (1) versus measured
coherence lifetime, including any normalization of the jumps.
With those data, fit the entire complex data jointly, parameterize
PSD via C=B B^T, compare likelihood and SAKE-DT sensitivities, and
profile rho_ef against pulse and relaxation nuisance parameters.
Test whether 2Q-only versus joint channels can distinguish models,
not whether seemingly similar fit spectra imply equal correlation.
No author contact has been made.

## GRIP extension (22 December 2026)

The fixed-variance response metric and three-projection comparison
are complete for 2Q, 1Q–2Q and joint objectives. See
[analysis/grip_mueller_notes.md](analysis/grip_mueller_notes.md)
for the exact graph reduction, objective weighting, numerical
validation, selected covariances and reproducibility commands.
The original Mueller Lindblad model remains PSD. The GRIP
comparison concerns only the counterfactual rate model.
