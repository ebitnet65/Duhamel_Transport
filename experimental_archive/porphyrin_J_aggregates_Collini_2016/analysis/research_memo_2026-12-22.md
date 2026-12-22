# SAKE-DT experimental case study 01: porphyrin J-aggregates
**Working research memorandum — 22 December 2026**  
**Source:** Bolzonello, Fassioli and Collini, J. Phys. Chem. Lett. 7, 4996–5001 (2016), DOI [10.1021/acs.jpclett.6b02433](https://doi.org/10.1021/acs.jpclett.6b02433).

## Scientific objective

Establish whether a physically admissible open-system generator can account for the measured SQ, ZQ and DQ spectroscopic observables while separating delocalization-induced correlations from genuine spatial correlations in molecular-site fluctuations. This is the first experimental application proposed for the JCP SAKE-DT manuscript and the companion linewidth-sum-rule paper [arXiv:2612.28586](https://arxiv.org/abs/2612.28586). This memorandum records **independent simulations and a diagnostic of published model parameters**, not an inference from acquired experimental arrays.

## 1. Baseline reproduction

Use the four electronic states 0, 1, 3, and f=(1,2) in SI Eqs. S.8–S.10, lifted to two vibrational modes:

$$H = \sum_j E_j |j\rangle\langle j| +
\sum_{\alpha}\left[\omega_\alpha a_\alpha^\dagger a_\alpha+
g_\alpha(a_\alpha+a_\alpha^\dagger)(|1\rangle\langle3|+|3\rangle\langle1|)\right].$$

| Parameter | Value | Status |
|---|---:|---|
| E1, E3, Ef | 20400, 20780, 40970 cm^-1 | SI p. 9 |
| Vibrational frequencies | 258, 334 cm^-1 | SI pp. 8–9 |
| g/omega | 0.24, 0.20 | SI p. 9 |
| Temperature | 295 K | SI S4.3 |
| N | 13 sites | Chosen within reported estimate 12–14 |
| Vibronic cutoff | 4 states per mode | Refined calculation; 64-state Hilbert space |
| Laser center, intensity FWHM | 20420, 450 cm^-1 | Approximate Gaussian inferred visually from Fig. 1, not measured arrays |
| Initial vibrational distribution | Boltzmann at 295 K | Assumption |
| RP/NR t1 scan | 0–75 fs; t2=0 | Experimental window; simulated coarser increment |
| DQC t2 scan | 0–150 fs; t1=0 | Assumed window; exact DQC scan requested |
| Integrated time step | 1 fs | Refined calculation |
| Transition dipoles | 13-site open hard-core chain, normalized to bright transition | Reconstructed, not authors' numerical parameters |

Use the electronic-projector pure-dephasing dissipator of SI Eq. S.17, including no population transfer, as in the published effective model. The third-order response is computed in a rotating frame via coherence-order blocks and a perturbative field-label hierarchy, including all six chronological pulse-label orders at finite width. This incorporates pulse overlap rather than forcing a single ordering. The SI super-Gaussian t3 filter is included. The calculation qualitatively reproduces the RP diagonal elongation, NR antidiagonal elongation, and signed DQC resonance pair in Fig. 2. Weak dispersive features and amplitudes differ; this is not a pixel-identical replication and no experimental spectra have been fitted.

## 2. Recovering the effective covariance

For SI Eq. S.17, diagonal projectors provide effective fluctuations of the excited-state energies with the ground state as the reference. In units ps^-1 (integrated angular-frequency white-noise covariance),

$$\mathcal D_K\rho=-\tfrac12\sum_{ij} K_{ij}[P_i,[P_j,\rho]],\qquad
\Gamma_{ij}=\tfrac12(K_{ii}+K_{jj}-2K_{ij}),\quad K_{0i}=0.$$

Thus $K_{ii}=2\Gamma_{0i}$ and $K_{ij}=\Gamma_{0i}+\Gamma_{0j}-\Gamma_{ij}$. Using the six rates listed on SI p. 9:

$$
K_{\rm reported}=\begin{pmatrix}52&62.2&40\\62.2&80&0\\40&0&80\end{pmatrix},\quad
\lambda(K_{\rm reported})=(-9.26513,80,141.26513)\ {\rm ps}^{-1}.
$$

The determinant is -104707.2 ps^-3. The 1,3 principal block is positive definite and gives an effective normalized excitonic cross-covariance $\xi_{13}=62.2/\sqrt{52\,80}=0.96437$. For an ideal uniform open-chain model with independent identical site-gap noise, the 1,3 exciton participation weights give normalized overlap 2/3. This is a reference case, not a universal bound; unequal site variances, transfer, finite memory, disorder, and vibronic mixing can change the inferred correlation. In particular $\xi_{13}$ is **not** a directly measured molecular-site noise correlation.

The full matrix implied by the stated, rounded phenomenological rates is indefinite. For the electronic pure-dephasing map alone, a normalized equal coherent superposition of all four states evolves to a density matrix with a minimum eigenvalue of -0.002135 at 1 fs. Thus the rate choices taken literally in Eq. S.17 do not give a positive evolution for every initial state. This is a model-level consistency finding, not an observation from experiment or a claim about the authors' actual code. Confirm their rate conventions, parameter values and implementation before drawing stronger conclusions.

## 3. Controlled positive-semidefinite model

Hold all diagonal entries and the whole single-exciton 1,3 block A fixed. With b=(K1f,K3f) and c=Kff, the allowed region is $b^T A^{-1}b\le c$. Project the reported b=(40,0) onto the Schur-complement ellipse using Euclidean distance and a small (10^-6 ps^-1) interior margin.

$$K_{\rm PSD}=\begin{pmatrix}52&62.2&25.39723\\62.2&80&10.92431\\25.39723&10.92431&80\end{pmatrix}.$$

Its eigenvalues are approximately (2.89e-8,72.10015,139.89985) ps^-1.

| Coherence | Reported (ps^-1) | PSD (ps^-1) |
|---|---:|---:|
| 01 | 26 | 26 |
| 03 | 40 | 40 |
| 0f | 40 | 40 |
| 13 | 3.8 | 3.8 |
| 1f | 26 | 40.60277 |
| 3f | 80 | 69.07569 |

This preserves the ground-to-SQ, ground-to-DQ and 1–3 coherence decay rates. It is one controlled admissible alternative, NOT the unique closest covariance under other norms or a spectrally optimized fit.

## 4. Spectral consequences

Define relative error as $\|S_{\rm PSD}-S_{\rm reported}\|_2/\|S_{\rm reported}\|_2$ on identical complex grids. Also profile out a single complex scale independently for each sector, minimizing $\|aS_{\rm PSD}-S_{\rm reported}\|_2$. Numbers from the refined finite-pulse run:

| Sector | Relative complex difference | After optimal global complex scaling | Numerical refinement difference, reported / PSD |
|---|---:|---:|---:|
| Absorption | numerical zero | numerical zero | 0.89% / 0.89% |
| RP | 25.08% | 13.79% | 0.93% / 0.98% |
| NR | 26.47% | 14.47% | 1.07% / 1.21% |
| DQC | 28.21% | 15.46% | 1.03% / 1.16% |

The refinement compares n=3, time step 1.5 fs, scan step ~3 fs to n=4, time step 1 fs, scan step ~2 fs. This is a combined numerical stability check, not exhaustive convergence in the pulse model or processing.

![Finite-pulse spectral difference; common per-sector normalization for upper two rows, separately scaled difference row](reproduction_finite_refined/comparison.png)

![Linear absorption overlay](reproduction_finite_refined/linear.png)

The linear spectra are invariant by construction. The DQC ground-to-double-exciton propagation is also unchanged, yet the DQC map changes because its final coherence interval contains interfering ground-to-exciton and exciton-to-double-exciton contributions. Thus full complex line shapes test aspects of joint physical admissibility that a single linewidth cannot.

## 5. Applying the sum rule without confusing exciton states

The lowest double-exciton state is f=(1,2), whereas the fitted optically bright single-exciton rates refer to 1 and 3. Their sum cannot simply be subtracted from the f linewidth as though f=(1,3). We need the appropriate microscopic aggregate or effective-state relation and constraints on dark-state |2>, including transfer. The 280 fs redistribution time (main text Table 1) is not an independently measured sum of pairwise rates. The 265 fs coherence decay is a fitted electronic-dominant component and should not automatically be treated as a pure-dephasing rate in a model that retains population transfer.

## 6. Next scientific milestone

- A: reproduce the published effective parameter choices with original pulse, dipole and processing information.
- B: controlled PSD covariance projection as above.
- C: use SAKE-DT to fit physically admissible $K=BB^T$ to A's synthetic spectra, profiling calibration/phase and assessing irreducible model mismatch.
- D: fit actual measured LA/RP/NR/DQC simultaneously using the same treatment of pulses, windows, masks and noise. Compare independent-site noise, shared-mode/finite-length models and a flexible PSD covariance; introduce population transfer and quantify which noise directions are identifiable.
- Cross-check the recovered widths with the appropriate sum-rule identity. In experimental inference, use the projected, weighted real-stacked Jacobian after nuisance parameters, profile likelihoods/replicates for confidence intervals, and withheld waiting times or sectors for validation.

Do not infer which model agrees better with experiment until numerical experimental arrays are obtained. See [targeted data request](../data_request_Collini_2026-12-22.md).

## Reproducibility and provenance

Original paper and SI are archived under ../papers and ../supporting_information. The existing [reproduction notes](reproduction_notes.md) contain exact run commands and assumptions; [driver](reproduce_collini.py) and [validator](validate_collini.py) implement the simulations and checks. Refined run: [settings and numerical results](reproduction_finite_refined/summary.json), [validation metrics](reproduction_finite_refined/validation.json), [complex arrays](reproduction_finite_refined/spectra.npz). The raw experimental inputs remain unavailable. Results, imported PDFs and future data are excluded from automatic Git tracking pending redistribution decisions; reproducibility source and notes may be versioned. No remote changes or emails have been made.
