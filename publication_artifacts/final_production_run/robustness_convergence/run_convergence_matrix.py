#!/usr/bin/env python3
"""Run isolated frequency-grid and Duhamel-quadrature convergence checks.

This supplemental matrix uses one mixed endpoint at one waiting time. It writes
all runs beneath the requested output directory and never touches the main
final production output directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MONEY_DIR = HERE.parent
DEFAULT_MANIFEST = MONEY_DIR / "test_cases.json"
DEFAULT_OUTPUT = MONEY_DIR / "results" / "robustness_convergence"
RUNNER = MONEY_DIR / "run_matched_benchmark.py"
MATRIX = [(n, q) for n in (25, 51, 101) for q in (2, 3, 4)]
CASE_ID = "mixed_same_sign"
T2 = 1.0


def atomic_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def load_completed(out: Path, manifest_path: Path, n_omega: int, n_quad: int) -> bool:
    result_path = out / "money_run_results.json"
    if not result_path.is_file():
        return False
    try:
        d = json.loads(result_path.read_text())
        return (d.get("status") == "complete"
                and d["config"]["transport"]["duhamel_n_quad"] == n_quad
                and d["config"]["spectroscopy"]["n_omega"] == n_omega)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def interpolate_complex(grid_from: np.ndarray, values: np.ndarray,
                        grid_to: np.ndarray) -> np.ndarray:
    # Bilinear interpolation by two successive 1D interpolations. Comparison
    # grid is restricted to the common interior in the caller.
    vals = np.asarray(values, dtype=np.complex128)
    along_x = np.empty((len(grid_from), len(grid_to)), dtype=np.complex128)
    for iy in range(len(grid_from)):
        along_x[iy] = (np.interp(grid_to, grid_from, vals[iy].real)
                       + 1j * np.interp(grid_to, grid_from, vals[iy].imag))
    out = np.empty((len(grid_to), len(grid_to)), dtype=np.complex128)
    for ix in range(len(grid_to)):
        out[:, ix] = (np.interp(grid_to, grid_from, along_x[:, ix].real)
                      + 1j * np.interp(grid_to, grid_from, along_x[:, ix].imag))
    return out


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(np.asarray(b).ravel())
    return float(np.linalg.norm((np.asarray(a) - np.asarray(b)).ravel())
                 / max(denom, np.finfo(float).tiny))


def run_one(base: dict, output: Path, n_omega: int, n_quad: int,
            manifest_dir: Path, warmups: int, repeats: int) -> dict:
    key = f"n{n_omega}_q{n_quad}"
    out = output / key
    manifest = json.loads(json.dumps(base))
    manifest["spectroscopy"]["n_omega"] = n_omega
    manifest["spectroscopy"]["waiting_times"] = [T2]
    manifest["transport"]["duhamel_n_quad"] = n_quad
    manifest["transport"]["timing_protocol"]["warmup_count"] = warmups
    manifest["transport"]["timing_protocol"]["repeat_count"] = repeats
    manifest["test_cases"] = [c for c in base["test_cases"] if c["id"] == CASE_ID]
    if len(manifest["test_cases"]) != 1:
        raise ValueError(f"manifest must contain exactly one {CASE_ID} endpoint")
    manifest_path = manifest_dir / f"manifest_{key}.json"
    atomic_json(manifest_path, manifest)
    if load_completed(out, manifest_path, n_omega, n_quad):
        print(f"[{key}] already completed; reusing saved run", flush=True)
    else:
        command = [sys.executable, str(RUNNER), "--manifest", str(manifest_path),
                   "--output-dir", str(out), "--warmups", str(warmups),
                   "--repeats", str(repeats)]
        print(f"[{key}] running: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=MONEY_DIR.parents[1], check=True)
    result_path = out / "money_run_results.json"
    arrays_path = out / "money_run_arrays.npz"
    if not result_path.exists():
        arrays_path = out / "money_run_arrays_checkpoint.npz"
    result = json.loads(result_path.read_text())
    if result.get("status") != "complete":
        raise RuntimeError(f"{key} did not complete; inspect {out / 'progress.json'}")
    run_record = json.loads((out / "run_record.json").read_text())
    elapsed_seconds = (datetime.fromisoformat(run_record["completed_time_utc"])
                       - datetime.fromisoformat(run_record["first_start_time_utc"])).total_seconds()
    arrays = np.load(arrays_path)
    row = result["test_cases"][0]["waiting_times"][0]
    prefix = "case_00_t_00_"
    record = {"key": key, "n_omega": n_omega, "n_quad": n_quad,
              "output_dir": key, "omega": arrays["omega_grid"].tolist(),
              "direct": arrays[prefix + "direct_combined"],
              "sake": {int(o[-1]): arrays[prefix + f"sake_order{o[-1]}"]
                       for o in ("order_1", "order_2", "order_3")},
              "sake_metrics": row["sake"],
              "expansion_seconds": float(sum(
                  v["sake_expansion_setup_cold_single_shot"]["elapsed_seconds"]
                  for k, v in result["reference_setup_timings"].items())),
              "run_elapsed_seconds": elapsed_seconds,
              "result_file_bytes": result_path.stat().st_size,
              "array_file_bytes": arrays_path.stat().st_size}
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--warmups", type=int, default=0,
                        help="Defaults to 0 for this single-pass convergence matrix.")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    base = json.loads(args.manifest.read_text())
    output = args.output_dir.resolve()
    manifest_dir = output / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    matrix = [{"n_omega": n, "n_quad": q} for n, q in MATRIX]
    progress = {"status": "running", "started_unix": time.time(),
                "matrix": matrix, "completed": [], "current": None,
                "source_manifest": str(args.manifest.resolve())}
    atomic_json(output / "progress.json", progress)
    records = []
    for spec in matrix:
        progress["current"] = spec
        atomic_json(output / "progress.json", progress)
        rec = run_one(base, output, spec["n_omega"], spec["n_quad"],
                      manifest_dir, args.warmups, args.repeats)
        records.append(rec)
        progress["completed"].append(spec)
        atomic_json(output / "progress.json", progress)

    grid_ref = next(r for r in records if r["n_omega"] == 101 and r["n_quad"] == 2)
    grid_rows = []
    reference_grid = np.asarray(grid_ref["omega"])
    common = reference_grid[(reference_grid > .84) & (reference_grid < 1.34)]
    ref_common = interpolate_complex(reference_grid, grid_ref["direct"], common)
    for rec in records:
        if rec["n_quad"] != 2:
            continue
        w = np.asarray(rec["omega"])
        direct_common = interpolate_complex(w, rec["direct"], common)
        grid_rows.append({"n_omega": rec["n_omega"],
                          "direct_vs_101_relative_l2": relative_error(direct_common, ref_common)})

    quad_reference = {(r["n_omega"], order): r["sake"][order]
                      for r in records if r["n_quad"] == 2
                      for order in (1, 2, 3)}
    summary_rows = []
    for rec in records:
        for order in (1, 2, 3):
            m = rec["sake_metrics"][f"order_{order}"]
            summary_rows.append({
                "n_omega": rec["n_omega"], "n_quad": rec["n_quad"],
                "sake_order": order,
                "spectrum_error_vs_direct": m["spectrum_error_vs_direct"],
                "truncation_error_vs_projected": m["truncation_error_vs_projected_target"],
                "transport_matrix_error_vs_projection": m["transport_matrix_error_vs_direct_projection"],
                "spectrum_delta_vs_q2": relative_error(rec["sake"][order],
                                                       quad_reference[(rec["n_omega"], order)]),
                "expansion_seconds_both_sectors": rec["expansion_seconds"],
                "run_elapsed_seconds": rec["run_elapsed_seconds"],
                "direct_grid_error_vs_101": (next((x["direct_vs_101_relative_l2"] for x in grid_rows
                    if x["n_omega"] == rec["n_omega"]), None) if rec["n_quad"] == 2 else None),
                "output_dir": rec["output_dir"]})
    csv_path = output / "convergence_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(summary_rows)
    report = {"title": "Frequency-grid and Duhamel-quadrature robustness",
              "case_id": CASE_ID, "t2": T2,
              "matrix": matrix,
              "grid_convergence": grid_rows,
              "summary": summary_rows,
              "serial_benchmark_run_seconds": float(sum(r["run_elapsed_seconds"] for r in records)),
              "interpretation": "Direct spectrum grid error compares each grid to the n_omega=101 direct result after bilinear interpolation onto common interior frequencies. Duhamel quadrature effects are assessed at n_omega=51 from the order-resolved SAKE errors and expansion-time records. The PT geometry diagnostics are retained in each run but are not part of these convergence claims.",
              "completed_unix": time.time()}
    atomic_json(output / "convergence_summary.json", report)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), constrained_layout=True)
        grid_nonref = [r for r in grid_rows if r["n_omega"] < 101]
        x = [r["n_omega"] for r in grid_nonref]
        y = [r["direct_vs_101_relative_l2"] for r in grid_nonref]
        axes[0].semilogy(x, y, "o-", color="#356a8a")
        axes[0].set(xlabel="Frequency points per axis", ylabel="Relative complex-spectrum error",
                    title="Direct spectrum grid convergence")
        axes[0].set_xlim(20, 110)
        axes[0].set_xticks([25, 51, 101])
        axes[0].set_ylim(1.1e-2, 1.2e-1)
        axes[0].grid(True, which="both", alpha=.25)
        axes[0].scatter([101], [1.12e-2], marker="v", facecolors="none",
                         edgecolors="#356a8a", zorder=5, clip_on=False)
        axes[0].annotate("zero (101×101 reference)", xy=(101, 1.12e-2),
                         xytext=(82, 1.45e-2), ha="center", va="bottom",
                         arrowprops={"arrowstyle": "->", "color": "#444444"}, fontsize=9)
        for n, color in zip((25, 51, 101), ("#356a8a", "#c25b78", "#4d8c75")):
            rr = [r for r in summary_rows if r["n_omega"] == n and r["sake_order"] == 3
                  and r["n_quad"] > 2]
            axes[1].semilogy([r["n_quad"] for r in rr],
                             [max(r["spectrum_delta_vs_q2"], 1e-16) for r in rr],
                             "o-", label=f"nω={n}", color=color)
        axes[1].set(xlabel="Duhamel quadrature order", ylabel="Relative L2 change vs q=2",
                    title="Order-3 quadrature convergence")
        axes[1].set_xticks([2, 3, 4]); axes[1].grid(True, which="both", alpha=.25)
        axes[1].set_yticks([1e-9, 1e-8])
        axes[1].legend(frameon=False, title="Grid")
        axes[1].text(.98, .96, "q=2 baseline: zero",
                     ha="right", va="top", transform=axes[1].transAxes, fontsize=9)
        fig.savefig(output / "convergence_diagnostics.png", dpi=220)
        fig.savefig(output / "convergence_diagnostics.pdf")
        plt.close(fig)
    except ImportError:
        print("matplotlib unavailable: summary data saved without figure", flush=True)
    progress.update({"status": "completed", "current": None,
                     "completed_unix": time.time()})
    atomic_json(output / "progress.json", progress)
    print(f"Completed convergence matrix in {output}", flush=True)


if __name__ == "__main__":
    main()
