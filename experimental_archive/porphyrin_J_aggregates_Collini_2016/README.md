# Porphyrin J-aggregates

**Reference:** Bolzonello, Fassioli & Collini (2016)  
**DOI:** https://doi.org/10.1021/acs.jpclett.6b02433  
**Status:** First target; paper and SI verified locally on 2026-12-22. Numerical experimental arrays not yet available. Independent finite-pulse reproduction and constrained covariance comparison completed; awaiting numerical experimental arrays.

## Source inventory

| File | Source / DOI | Date obtained | License / access | Notes |
|---|---|---|---|---|
| acs.jpclett.6b02433.pdf | 10.1021/acs.jpclett.6b02433 | 2026-12-22 | Supplied by Eric; reuse not verified | Local PDF verified |
| jz6b02433_si_001.pdf | 10.1021/acs.jpclett.6b02433 (SI) | 2026-12-22 | Supplied by Eric; reuse not verified | Local PDF verified |

## Experimental metadata
- Sample and conditions: H2TPPS linear J aggregates, 295 K.
- Detection and pulse sequence: heterodyne BOXCARS; separate R/NR/DQC.
- Coherence intervals and transformed axes: R/NR (omega1,t2,omega3), DQC (Omega2,omega3;t1=0).
- Frequency/time units: published cm^-1 and fs; actual recorded axes requested.
- Complex quadratures and phasing: published real maps; complex numerical files requested.
- Windowing and instrumental response: SI super-Gaussian t3 filter; numerical laser spectrum/processing requested.
- Replicates/noise covariance: at least three experimental sets averaged in paper; separate arrays if available.
- Independent transfer and relaxation measurements: reported 280 fs redistribution and 265 fs electronic-dominant coherence; not independent pairwise transfer rates.

## Reanalysis
- Homogeneous single-/double-quantum linewidths:
- Applicability of sum rule and transfer correction:
- SAKE-DT model, nuisance parameters and identifiability:
- Covariance estimate, uncertainty and assumptions:

## Initial findings

See `analysis/preliminary_dephasing_audit.md` for the reported rates, covariance reconstruction, positivity diagnostic and proposed experimental data request.

### Local source integrity
- `papers/acs.jpclett.6b02433.pdf`: SHA-256 `4559a64f39fadd832989657c557bc250c9628dcf600c3de2aa5216db5950102f`
- `supporting_information/jz6b02433_si_001.pdf`: SHA-256 `f38a2db78382667ec9da449b36e15402308888be17b145654a6f981e7b581d41`

## Reproduction and data acquisition

- [Research memorandum, 2026-12-22](analysis/research_memo_2026-12-22.md): consolidated model, covariance diagnostic, spectral results and next steps.
- [Targeted experimental data request](data_request_Collini_2026-12-22.md): what, why, and interoperable format.
- [Draft email to Elisabetta](email_draft_Collini_2026-12-22.md): not sent.
