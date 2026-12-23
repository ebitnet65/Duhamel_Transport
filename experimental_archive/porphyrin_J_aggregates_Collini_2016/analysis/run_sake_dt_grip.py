"""Apply package GRIP to Collini's formal rate-model response.

Example from the repo root (after installing sake-dt):
python experimental_archive/porphyrin_J_aggregates_Collini_2016/analysis/run_sake_dt_grip.py --quick

This reproduces a *computed* literature-parameter reference, not experimental
data. Equal-relative complex L2 weighting per channel is not a noise model.
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from grip_collini import Forward, X0, cov, CHANNELS
from sake_dt.grip import correlation3_set, project_endpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="reduced-grid smoke test only")
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--channels", nargs="+", choices=CHANNELS, default=CHANNELS)
    args = p.parse_args()
    if len(set(args.channels)) != len(args.channels):
        p.error("channels must not repeat")
    settings = dict(n=1, dt=3., scan_step=15., grid=21) if args.quick else dict(n=3, dt=1.5, scan_step=3., grid=91)
    forward = Forward(**settings)
    channels = args.channels

    # Forward.evaluate already gives normalized packed real/imaginary
    # spectra differences from X0 and the corresponding analytic tangent.
    # GRIP is invariant to this fixed translation of the observable.
    result = project_endpoint(
        lambda x: forward.evaluate(x, channels)[0],
        X0, correlation3_set(),
        jacobian_fn=lambda x: forward.evaluate(x, channels)[1],
        nonlinear=not args.local_only,
    )
    report = result.to_dict()
    report.update({
        "settings": settings, "smoke_test_only": args.quick,
        "training_channels": channels,
        "weighting": "normalized per channel, joint RMS; no noise calibration",
        "original_covariance_eigenvalues": np.linalg.eigvalsh(cov(X0)).tolist(),
        "selected_covariance_eigenvalues": np.linalg.eigvalsh(cov(result.endpoint)).tolist(),
        "relative_mismatch_all_channels": {
            ch: forward.err(result.endpoint, [ch]) for ch in CHANNELS
        },
        "note": "Formal computed reference, not calibrated experimental data.",
    })
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
