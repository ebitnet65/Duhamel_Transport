# SAKE-DT manuscript data and code release

This directory contains the source code, notebooks, production scripts, and selected numerical results used to support the SAKE-DT manuscript. It is a source and reproducibility package; the manuscript itself remains in the publisher/Overleaf source.

## Contents and reproduction

- Core Liouville, Duhamel transport, SAKE, pathway transport, and dimer model modules are at the top level and in `sake_dt/`.
- Seven Jupyter notebooks are in `notebooks/`. See `notebooks/README.md` for their order and runtime notes.
- Figure-generation drivers, manifests, and machine-readable data are in `publication_artifacts/`. Rendered figures are excluded because the included scripts regenerate them. Start with `publication_artifacts/final_production_run/README.md`; the correlated-dephasing DQC calculation has a dedicated `DQC_REPRODUCTION.md`.
- Additional DQC fixed-waiting-time spectrum materials are in `exploratory/dqc_fixed_t2_2d/`.
- Install dependencies as described by `pyproject.toml` and the individual reproduction guides. Some full production calculations are computationally intensive.

## Release provenance

This archive was assembled from the SAKE-DT development repository at local source revision `af01c18ff7a5ceb9118d7f56cef71f2f84251cac`, with the then-current manuscript production edits and DQC materials included. Rendered figure files, generated caches, ignored full-run checkpoints, temporary smoke runs, and nested archives were excluded. The figure scripts and their required numerical results are retained. See `SHA256SUMS.txt` to verify file integrity.

No DOI has been assigned to this manuscript data release yet. Add the Zenodo DOI to the manuscript data-availability statement after the record is deposited.

## License

See `LICENSE` and `CITATION.cff` for licensing and existing software citation metadata. The DOI in that citation metadata refers to an earlier software release, not this manuscript data release.
