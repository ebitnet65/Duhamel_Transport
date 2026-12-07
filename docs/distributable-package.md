# Installing and using SAKE-DT

SAKE-DT now has installable Python project metadata in `pyproject.toml`. It
ships the model-independent Liouville transport, automatic-differentiation,
Duhamel, pathway-frame, geodesic, and dimer-observability modules. The
established module imports remain available for existing research scripts;
new code may use the `sake_dt` namespace, for example:

```python
from sake_dt import Liouville_transport_general as general
from sake_dt import Liouville_autodiff as autodiff
```

The core install requires NumPy and SciPy. Optional extras are available for
AD (`.[autodiff]`), plotting (`.[plot]`), notebooks (`.[notebooks]`), and tests
(`.[test]`). Install all development and notebook dependencies with
`python -m pip install -e ".[all]"`. JAX accelerator installation remains
platform-specific; use the official JAX instructions for GPU systems. The
source code and included notebooks are licensed under Creative Commons
Attribution 4.0 International (CC BY 4.0; SPDX identifier
`CC-BY-4.0`). The license notice and canonical legal-code link are in
`LICENSE`.

The notebooks in `notebooks/` cover the model and signal, Duhamel transport,
custom Liouvillian workflow, iterative SAKE recovery, the current paper's
four-control inverse fit, and its fixed-endpoint geometric route comparison.
See [`notebooks/README.md`](../notebooks/README.md) for the learning order and
the distinction between loading saved results and rerunning expensive drivers.

The paper-specific production scripts remain in
`publication_artifacts/final_production_run/`; they are research workflows tied to the
repository checkout, not installed command-line entry points. They write
machine-readable JSON/NPZ provenance and arrays before figures are rendered.
