"""Public import namespace for the SAKE-DT research software.

This distributable release preserves established module names and exposes
them under ``sake_dt`` for new projects.
"""

from importlib import import_module
import sys

__version__ = "0.2.0"

_MODULES = (
    "Liouville_autodiff",
    "Liouville_covariant_transport",
    "Liouville_duhamel",
    "Liouville_geodesics",
    "Liouville_pathway_parallel_transport",
    "Liouville_transport_expansion",
    "Liouville_transport_general",
    "dimer_acquisition_truth",
    "dimer_covariant_geometry",
    "dimer_endpoint_inversion",
    "dimer_spectral_observable",
    "exciton_dimer_autodiff",
    "exciton_dimer_model",
    "spectral_observability",
)

for _name in _MODULES:
    _module = import_module(_name)
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module

del _module, _name, import_module, sys
