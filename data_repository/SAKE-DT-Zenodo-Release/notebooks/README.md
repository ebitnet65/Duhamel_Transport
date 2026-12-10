# SAKE-DT notebooks

Start with `01_model_and_signal_demo.ipynb` for the optical model and complex
2D spectra, then `02_duhamel_transport_beta_analysis.ipynb` for autodiff and
transport, and `03_custom_model_workflow.ipynb` to adapt a new Liouvillian.
Notebook 04 demonstrates iterative recovery on a compact multi-target suite.
Notebooks 05 and 06 reproduce and inspect the exact inverse-recovery and
state--generator-metric route calculations reported in the current paper.
Notebook 07 compares direct spectra, common-start SAKE/PT spectra, and their
pathway-coordinate maps at the fitted endpoint.

Install the repository in editable mode with notebook support:

```bash
python -m pip install -e ".[all]"
```

For the paper-specific notebooks, run Jupyter from the repository checkout.
The expensive inverse and geodesic runs are opt-in in notebook cells; by
default they load the checked-in JSON/NPZ benchmark results. Re-running them
requires JAX and can take substantially longer than opening the saved results.
