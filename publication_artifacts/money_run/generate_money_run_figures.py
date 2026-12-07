#!/usr/bin/env python3
"""Generate publication figures from the matched dimer transport benchmark.

This driver reads the archived benchmark JSON/NPZ only. It does not rerun the
Liouvillian or alter benchmark data. Parallel transport is visualized as a
pathway-frame geometry diagnostic, never as a spectrum predictor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "publication_artifacts/money_run/results/full_run"
DEFAULT_OUTPUT = ROOT / "publication_artifacts/money_run/figures/full_run"

COLORS = ["#355C7D", "#C06C84", "#6C9A8B", "#E09F3E", "#7A6FA8",
          "#4D908E", "#B56576", "#577590", "#9C6644"]
ORDER_COLORS = {1: "#4C78A8", 2: "#F2A541", 3: "#2A7F62"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "figure.titlesize": 14,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.facecolor": "white", "figure.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def _load(results_dir: Path):
    meta_path = results_dir / "money_run_results.json"
    arrays_path = results_dir / "money_run_arrays.npz"
    if not meta_path.exists() or not arrays_path.exists():
        raise FileNotFoundError(
            f"Need completed benchmark outputs: {meta_path} and {arrays_path}"
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        raise ValueError(f"Benchmark status is {metadata.get('status')!r}, not 'complete'")
    with np.load(arrays_path) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    return metadata, arrays


def _case_time_records(metadata):
    records = []
    for ci, case in enumerate(metadata["test_cases"]):
        for ti, row in enumerate(case["waiting_times"]):
            records.append((ci, ti, case["case_id"], row))
    return records


def _save(fig, output: Path, stem: str):
    for suffix, kwargs in (("pdf", {}), ("svg", {}), ("png", {"dpi": 360})):
        fig.savefig(output / f"{stem}.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def figure_sake_convergence(metadata, out: Path):
    cases = metadata["test_cases"]
    times = [float(x) for x in metadata["config"]["spectroscopy"]["waiting_times"]]
    ncols = min(3, max(1, len(cases)))
    nrows = math.ceil(len(cases) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 2.75*nrows), sharex=True, sharey=True,
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ci, case in enumerate(cases):
        ax = axes.flat[ci]
        for ti, t2 in enumerate(times):
            row = case["waiting_times"][ti]
            errors = [row["sake"][f"order_{n}"]["spectrum_error_vs_direct"]
                      for n in (1, 2, 3)]
            ax.plot([1, 2, 3], np.maximum(errors, 1e-16), marker="o", lw=1.8, ms=4,
                    color=COLORS[ti], label=rf"$t_2={t2:g}$")
            # Projection floor is a separate basis limitation, not a SAKE order error.
            ax.axhline(max(row["projection_floor_complex_l2"], 1e-16), color=COLORS[ti],
                       lw=.8, alpha=.38, ls=(0, (2, 2)))
        ax.set_yscale("log")
        ax.set_title(case["case_id"].replace("_", " "), loc="left", fontweight="semibold")
        ax.grid(True, which="both", alpha=.2)
        if ci // ncols == nrows - 1:
            ax.set_xlabel("SAKE Duhamel expansion order")
        if ci % ncols == 0:
            ax.set_ylabel("Relative complex spectrum error")
        ax.set_xticks([1, 2, 3])
    axes.flat[0].legend(frameon=False, ncol=1, loc="best")
    for ax in axes[len(cases):]:
        ax.set_visible(False)
    fig.suptitle("SAKE spectral error (solid) and pathway-basis projection floor (dotted)",
                 fontsize=12, fontweight="bold")
    _save(fig, out, "figure1_sake_order_convergence")


def figure_sake_internal_convergence(metadata, out: Path):
    """Show coefficient/state errors alongside the potentially cancelling spectral error."""
    cases = metadata["test_cases"]
    times = [float(x) for x in metadata["config"]["spectroscopy"]["waiting_times"]]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), layout="constrained")
    metrics = [
        ("transport_matrix_error_vs_direct_projection", "Transport-map error vs projected target"),
        ("pathway_state_error_vs_direct_target", "Pathway-state error vs direct target"),
    ]
    for ax, (key, title) in zip(axes, metrics, strict=True):
        plotted = 0
        for ci, case in enumerate(cases):
            for ti, t2 in enumerate(times):
                row = case["waiting_times"][ti]
                values = [row["sake"][f"order_{n}"].get(key) for n in (1, 2, 3)]
                if any(v is None for v in values):
                    continue
                ax.plot([1, 2, 3], np.maximum(values, 1e-16), marker="o", ms=2.8,
                        lw=.9, alpha=.75, color=COLORS[ci],
                        ls=["-", "--", ":"][ti],
                        label=case["case_id"] if ti == 0 else "_nolegend_")
                plotted += 1
        ax.set_yscale("log"); ax.set_xticks([1, 2, 3]); ax.set_xlabel("SAKE expansion order")
        ax.set_ylabel("Relative error"); ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(True, which="both", alpha=.2)
        if plotted == 0:
            ax.text(.5, .5, "Metric not present in this results schema",
                    ha="center", va="center", transform=ax.transAxes, fontsize=10)
    # Case color is fixed across panels; line style encodes waiting time.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=6.5, ncol=3,
               loc="outside lower center")
    fig.suptitle("SAKE map and pathway-state convergence", fontsize=12, fontweight="bold")
    fig.text(.5, .94, "Color denotes case; line style denotes waiting time (shortest / middle / longest)",
             ha="center", fontsize=8)
    _save(fig, out, "figure1b_sake_internal_convergence")


def _pt_case_metrics(case, t_index, refinements):
    row = case["waiting_times"][t_index]
    pt = row["parallel_transport"]
    result = {"map_delta": [], "max_angle": [], "frame_condition": [], "gram": [], "unitarity": []}
    for factor in refinements:
        sector_records = [pt[sector][str(factor)] for sector in ("RP", "NRP")]
        # Direct sums across sectors are normalized by total frame rank only for map deltas.
        delta = [r.get("successive_transport_error_from_previous_refinement") for r in sector_records]
        delta = [x for x in delta if x is not None]
        result["map_delta"].append(float(np.sqrt(np.sum(np.square(delta)))))
        result["max_angle"].append(max(r["max_principal_angle_rad"] for r in sector_records))
        result["frame_condition"].append(max(r["max_frame_condition"] for r in sector_records))
        result["gram"].append(max(r["max_cumulative_gram_error"] for r in sector_records))
        result["unitarity"].append(max(r["max_local_unitarity_error"] for r in sector_records))
    return result


def figure_pt_refinement(metadata, out: Path, representative_time: float):
    cases = metadata["test_cases"]
    times = [float(x) for x in metadata["config"]["spectroscopy"]["waiting_times"]]
    t_index = int(np.argmin(np.abs(np.asarray(times) - representative_time)))
    t2 = times[t_index]
    refinements = [int(x) for x in metadata["config"]["transport"]["parallel_transport_refinement_factors"]]
    records = [_pt_case_metrics(case, t_index, refinements) for case in cases]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.4), layout="constrained")
    ax = axes[0, 0]
    for i, (case, rec) in enumerate(zip(cases, records, strict=True)):
        x, y = [], []
        for j, factor in enumerate(refinements):
            if j == 0:
                continue
            x.append(factor)
            y.append(rec["map_delta"][j])
        ax.plot(x, y, marker="o", ms=3.5, lw=1.4, color=COLORS[i], label=case["case_id"])
    ax.set_yscale("log"); ax.set_xscale("log", base=2)
    ax.set_xticks(refinements[1:], [str(x) for x in refinements[1:]])
    ax.set_xlabel("Refinement factor")
    ax.set_ylabel(r"Combined sector map change, $\sqrt{\sum_s\|T_r^{(s)}-T_{r/2}^{(s)}\|_F^2}$")
    ax.set_title("A · Pathwise transport-map refinement", loc="left", fontweight="bold")
    ax.grid(True, which="both", alpha=.2)
    ax.legend(frameon=False, ncol=2, fontsize=7)

    ax = axes[0, 1]
    for i, (case, rec) in enumerate(zip(cases, records, strict=True)):
        ax.plot(refinements, rec["max_angle"], marker="o", ms=3.5, lw=1.4,
                color=COLORS[i], label=case["case_id"])
    ax.set_xscale("log", base=2); ax.set_xticks(refinements, [str(x) for x in refinements])
    ax.set_xlabel("Refinement factor"); ax.set_ylabel("Maximum local principal angle (rad)")
    ax.set_title("B · Adjacent pathway-subspace rotation", loc="left", fontweight="bold")
    ax.grid(True, which="both", alpha=.2)

    case_names = [case["case_id"].replace("_", " ") for case in cases]
    ax = axes[1, 0]
    x = np.arange(len(cases)); width = .35
    for j, factor in enumerate(refinements):
        vals = [r["frame_condition"][j] for r in records]
        ax.scatter(x + (j - (len(refinements)-1)/2)*.055, vals, s=16,
                   color=plt.cm.viridis(j/(len(refinements)-1)), label=f"r={factor}")
    ax.set_xticks(x, case_names, rotation=30, ha="right")
    ax.set_yscale("log"); ax.set_ylabel("Maximum pathway-frame condition number")
    condition_values = np.asarray([v for rec in records for v in rec["frame_condition"]], dtype=float)
    positive_conditions = condition_values[np.isfinite(condition_values) & (condition_values > 0)]
    if positive_conditions.size:
        low = max(float(positive_conditions.min()) * .7, 1e-2)
        high = float(positive_conditions.max()) * 1.5
        if high <= low:
            high = low * 2
        ax.set_ylim(low, high)
    ax.set_title("C · Frame conditioning", loc="left", fontweight="bold")
    ax.grid(axis="y", which="both", alpha=.2); ax.legend(frameon=False, ncol=4)

    ax = axes[1, 1]
    all_stability = []
    for rec in records:
        all_stability += rec["gram"] + rec["unitarity"]
    floor = max(min([v for v in all_stability if v > 0], default=1e-16), 1e-16)
    for i, (case, rec) in enumerate(zip(cases, records, strict=True)):
        ax.plot(refinements, np.maximum(rec["gram"], floor), marker="o", ms=3,
                color=COLORS[i], lw=1.2, alpha=.9)
        ax.plot(refinements, np.maximum(rec["unitarity"], floor), marker="x", ms=3,
                color=COLORS[i], lw=1.0, alpha=.6, ls=":")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(refinements, [str(x) for x in refinements])
    ax.set_xlabel("Refinement factor"); ax.set_ylabel("Numerical preservation error")
    ax.set_title("D · Cumulative Gram (solid) / local unitarity (dotted)", loc="left", fontweight="bold")
    ax.grid(True, which="both", alpha=.2)
    fig.suptitle(f"PT pathway-frame geometry (not a spectrum predictor) · $t_2={t2:g}$",
                 fontsize=12, fontweight="bold")
    _save(fig, out, "figure2_parallel_transport_refinement")


def _timing_samples(record):
    samples = np.asarray(record["samples_seconds"], dtype=float)
    if samples.size < 1 or not np.all(np.isfinite(samples)):
        raise ValueError("timing samples must be nonempty and finite")
    q25, med, q75 = np.quantile(samples, [.25, .5, .75])
    return float(med), float(q25), float(q75), int(samples.size)


def figure_timing(metadata, out: Path, representative_time: float):
    cases = metadata["test_cases"]
    times = [float(x) for x in metadata["config"]["spectroscopy"]["waiting_times"]]
    t_index = int(np.argmin(np.abs(np.asarray(times) - representative_time)))
    t2 = times[t_index]
    factors = [int(x) for x in metadata["config"]["transport"]["parallel_transport_refinement_factors"]]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 5.4))
    fig.subplots_adjust(left=.065, right=.985, top=.87,
                        bottom=.16 if len(cases) <= 3 else .30, wspace=.34)

    ax = axes[0]
    x = np.arange(len(cases)); offsets = {-1: -.22, 0: 0, 1: .22}
    for order in (1, 2, 3):
        med, low, high = [], [], []
        for case in cases:
            timing = case["waiting_times"][t_index]["sake"][f"order_{order}"]["timing"]
            m, q1, q3, n_samples = _timing_samples(timing)
            med.append(m); low.append(q1); high.append(q3)
        xpos = x + offsets[order-2]
        if n_samples >= 2:
            err = np.vstack([np.asarray(med)-np.asarray(low), np.asarray(high)-np.asarray(med)])
            ax.errorbar(xpos, med, yerr=err, fmt="o-", ms=3.5, lw=1.2,
                        capsize=2, color=ORDER_COLORS[order],
                        label=f"order {order} (median/IQR, n={n_samples})")
        else:
            ax.plot(xpos, med, "o-", ms=3.5, lw=1.2, color=ORDER_COLORS[order],
                    label=f"order {order} (n={n_samples}, no interval)")
    label_rotation = 0 if len(cases) <= 3 else 32
    label_alignment = "center" if label_rotation == 0 else "right"
    ax.set_xticks(x, [c["case_id"].replace("_", " ") for c in cases],
                  rotation=label_rotation, ha=label_alignment)
    ax.set_yscale("log"); ax.set_ylabel("SAKE online prediction time (s)")
    ax.set_title("A · SAKE evaluation", loc="left", fontweight="bold")
    ax.grid(True, axis="y", which="both", alpha=.2); ax.legend(frameon=False)

    ax = axes[1]
    refinement_colors = [plt.cm.viridis(.12 + .76*i/max(len(factors)-1, 1))
                         for i in range(len(factors))]
    for fi, factor in enumerate(factors):
        frame_elapsed, map_med, map_low, map_high = [], [], [], []
        for case in cases:
            per_sector = case["waiting_times"][t_index]["parallel_transport"]
            # Frame construction is a recorded cold single-shot, so show points
            # without uncertainty bars. Map composition has actual repeated samples.
            frame_elapsed.append(sum(
                per_sector[sec][str(factor)]["frame_build_timing_cold_single_shot"]["elapsed_seconds"]
                for sec in ("RP", "NRP")))
            sector_samples = [per_sector[sec][str(factor)]["transport_composition_timing"]["samples_seconds"]
                              for sec in ("RP", "NRP")]
            # RP and NRP are evaluated sequentially; sum paired repeated measurements.
            paired = np.sum(np.asarray(sector_samples), axis=0)
            med, q1, q3, n_samples = _timing_samples({"samples_seconds": paired.tolist()})
            map_med.append(med); map_low.append(q1); map_high.append(q3)
        shift = (fi - (len(factors)-1)/2) * .035
        xpos = np.arange(len(cases)) + shift
        if n_samples >= 2:
            map_err = np.vstack([np.asarray(map_med)-np.asarray(map_low),
                                 np.asarray(map_high)-np.asarray(map_med)])
            ax.errorbar(xpos, map_med, yerr=map_err, fmt="o", ms=2.8, lw=.8, capsize=1.5,
                        color=refinement_colors[fi], alpha=.85)
        else:
            ax.plot(xpos, map_med, "o", ms=2.8, color=refinement_colors[fi], alpha=.85)
        ax.scatter(xpos, frame_elapsed, marker="x", s=20,
                   color=refinement_colors[fi])
    ax.set_xticks(np.arange(len(cases)), [c["case_id"].replace("_", " ") for c in cases],
                  rotation=label_rotation, ha=label_alignment)
    ax.set_yscale("log"); ax.set_ylabel("PT operation time (s)")
    ax.set_title("B · PT frame and map work", loc="left", fontweight="bold")
    ax.grid(True, axis="y", which="both", alpha=.2)
    from matplotlib.lines import Line2D
    refinement_handles = [Line2D([], [], color=refinement_colors[i], marker="o", lw=1,
                                 label=f"r={factor}")
                          for i, factor in enumerate(factors)]
    refinement_legend = ax.legend(handles=refinement_handles, title="Refinement",
                                  frameon=False, fontsize=7, title_fontsize=7,
                                  loc="upper left", ncol=2)
    ax.add_artist(refinement_legend)
    operation_handles = [
        Line2D([], [], color="0.2", marker="o", lw=0,
               label=f"map composition · {'median/IQR' if n_samples >= 2 else f'n={n_samples}, no interval'}"),
        Line2D([], [], color="0.2", marker="x", lw=0, label="frame build · one shot"),
    ]
    ax.legend(handles=operation_handles, frameon=False, fontsize=7, loc="lower right")

    ax = axes[2]
    runtime = metadata["runtime"]
    setup_names = ["JAX derivatives"]
    setup_values = [runtime["jax_derivative_seconds_cold_single_shot"]]
    setup = metadata["reference_setup_timings"]
    exp_total = 0.0
    basis_total = 0.0
    t2_key = f"t2_{t2:g}"
    for key, rec in setup.items():
        if not key.startswith(t2_key):
            continue
        exp_total += rec["sake_expansion_setup_cold_single_shot"]["elapsed_seconds"]
        # Count only the phase-matched sectors for the selected waiting time.
        basis_total += (rec["basis_selection"]["median_seconds"]
                        + rec["reference_signals"]["median_seconds"]
                        + rec["reference_states"]["median_seconds"])
    setup_names += ["reference basis\nand signals", "SAKE chart\nsetup (RP+NRP)"]
    setup_values += [basis_total, exp_total]
    bars = ax.bar(np.arange(3), setup_values, color=["#6C5B7B", "#4C78A8", "#2A7F62"], width=.68)
    ax.set_xticks(np.arange(3), setup_names)
    ax.set_yscale("log"); ax.set_ylabel("Measured setup time (s)")
    ax.set_title(f"C · Setup at $t_2={t2:g}$", loc="left", fontweight="bold")
    ax.grid(True, axis="y", which="both", alpha=.2)
    for bar, value in zip(bars, setup_values, strict=True):
        ax.text(bar.get_x()+bar.get_width()/2, value*1.08, f"{value:.2g}", ha="center", fontsize=8)

    protocol = runtime["timing_protocol"]
    fig.suptitle(f"Measured compute effort at $t_2={t2:g}$\n"
                 f"warmups={protocol['warmups']}, repeats={protocol['repeats']} (IQR only for n ≥ 2)",
                 fontsize=12, fontweight="bold", y=.98)
    fig.text(.5, .018,
             "PT times are for pathway-frame construction and geometric map composition, not spectral prediction. "
             "SAKE evaluations and PT map composition show median/IQR only when at least two repeats exist; frame-build crosses and JAX setup are cold single-shot values. "
             "Reference-basis bars sum stage medians for this t₂; chart-setup bars sum RP+NRP cold one-shot times. "
             "",
             ha="center", fontsize=7)
    _save(fig, out, "figure3_timing_comparison")


def _map(ax, data, omega, *, title, cmap="RdBu_r", limit=None, label="response",
         absolute=False, show_colorbar=True):
    lim = float(limit if limit is not None else np.max(np.abs(data)))
    lim = max(lim, 1e-15)
    norm = Normalize(vmin=0, vmax=lim) if absolute else TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    values = np.abs(data) if absolute else data
    im = ax.imshow(values, origin="lower", interpolation="nearest",
                   cmap="magma" if absolute else cmap,
                   extent=[omega[0], omega[-1], omega[0], omega[-1]], aspect="equal",
                   norm=norm)
    if title:
        ax.set_title(title, loc="center", fontweight="semibold")
    ax.set_xlabel(r"excitation frequency $\omega_1$")
    ax.set_ylabel(r"emission frequency $\omega_3$")
    if show_colorbar:
        cb = plt.colorbar(im, ax=ax, fraction=.046, pad=.035)
        cb.ax.tick_params(labelsize=7); cb.set_label(label, fontsize=7)
    return im


def figure_representative_spectrum(metadata, arrays, out: Path, case_id: str, waiting_time: float):
    cases = metadata["test_cases"]
    case_ids = [c["case_id"] for c in cases]
    if case_id not in case_ids:
        raise ValueError(f"Representative case {case_id!r} absent; choose from {case_ids}")
    ci = case_ids.index(case_id)
    times = np.asarray(metadata["config"]["spectroscopy"]["waiting_times"], dtype=float)
    ti = int(np.argmin(np.abs(times-waiting_time)))
    t2 = float(times[ti])
    omega = arrays["omega_grid"]
    prefix = f"case_{ci:02d}_t_{ti:02d}_"
    direct = arrays[prefix+"direct_combined"]
    sake = arrays[prefix+"sake_order3"]
    signed_lim = float(max(np.max(np.abs(direct.real)), np.max(np.abs(direct.imag)),
                           np.max(np.abs(sake.real)), np.max(np.abs(sake.imag))))
    magnitude_lim = float(max(np.max(np.abs(direct)), np.max(np.abs(sake))))
    fig, axes = plt.subplots(3, 3, figsize=(12.2, 10.0), layout="constrained")
    row_specs = (("Target", direct), ("SAKE order 3", sake), ("Direct", direct))
    column_specs = (("Re", "real"), ("Im", "imag"), (r"$|S|$", "abs"))
    signed_mappable = magnitude_mappable = None
    for ir, (row_name, spectrum) in enumerate(row_specs):
        for ic, (column_name, component) in enumerate(column_specs):
            if component == "real":
                values = spectrum.real
                mappable = _map(axes[ir, ic], values, omega,
                                title=column_name if ir == 0 else "",
                                limit=signed_lim, show_colorbar=False)
                signed_mappable = mappable if signed_mappable is None else signed_mappable
            elif component == "imag":
                values = spectrum.imag
                mappable = _map(axes[ir, ic], values, omega,
                                title=column_name if ir == 0 else "",
                                limit=signed_lim, show_colorbar=False)
                signed_mappable = mappable if signed_mappable is None else signed_mappable
            else:
                mappable = _map(axes[ir, ic], spectrum, omega,
                                title=column_name if ir == 0 else "",
                                limit=magnitude_lim, absolute=True, show_colorbar=False)
                magnitude_mappable = mappable if magnitude_mappable is None else magnitude_mappable
        axes[ir, 0].set_ylabel(f"{row_name}\nemission frequency $\\omega_3$")
        axes[ir, 1].set_ylabel("")
        axes[ir, 2].set_ylabel("")
    fig.colorbar(signed_mappable, ax=axes[:, :2].ravel().tolist(), shrink=.82,
                 pad=.018, label="Response (Re, Im)")
    fig.colorbar(magnitude_mappable, ax=axes[:, 2].tolist(), shrink=.82,
                 pad=.035, label=r"Magnitude $|S|$")
    row = cases[ci]["waiting_times"][ti]
    err = row["sake"]["order_3"]["spectrum_error_vs_direct"]
    fig.suptitle(f"Target and SAKE complex spectra\n"
                 f"{case_id.replace('_',' ')}, $t_2={t2:g}$, order-3 relative complex error={err:.3e}",
                 fontweight="bold")
    fig.text(.5, -.012,
             "Target and Direct rows show the same direct target evaluation; SAKE order 3 is shown between them. "
             "All Re/Im panels share one signed scale, and all |S| panels share one magnitude scale.",
             ha="center", fontsize=8)
    _save(fig, out, "figure4_representative_complex_spectrum")


def main(argv=None, *, selected_figure=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--representative-case", default="mixed_same_sign")
    parser.add_argument("--waiting-time", type=float, default=1.0)
    parser.add_argument("--figure", choices=("all", "figure1", "figure1b", "figure2", "figure3", "figure4"),
                        default="all", help="Generate one figure or the complete figure set")
    args = parser.parse_args(argv)
    if selected_figure is not None:
        args.figure = selected_figure
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata, arrays = _load(args.results_dir)
    for name in ("omega_grid", "waiting_times"):
        if name not in arrays or not np.all(np.isfinite(arrays[name])):
            raise ValueError(f"missing or non-finite required array {name}")
    if not np.all(np.isfinite(arrays["omega_grid"])):
        raise ValueError("frequency grid has non-finite values")
    generators = {
        "figure1": lambda: figure_sake_convergence(metadata, args.output_dir),
        "figure1b": lambda: figure_sake_internal_convergence(metadata, args.output_dir),
        "figure2": lambda: figure_pt_refinement(metadata, args.output_dir, args.waiting_time),
        "figure3": lambda: figure_timing(metadata, args.output_dir, args.waiting_time),
        "figure4": lambda: figure_representative_spectrum(metadata, arrays, args.output_dir,
                                                            args.representative_case, args.waiting_time),
    }
    selected = list(generators) if args.figure == "all" else [args.figure]
    for figure_name in selected:
        generators[figure_name]()
    hashes = {}
    for p in (args.results_dir/"money_run_results.json", args.results_dir/"money_run_arrays.npz"):
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    provenance = {
        "source_results_dir": str(args.results_dir),
        "source_sha256": hashes,
        "study": metadata["study"],
        "case_ids": [x["case_id"] for x in metadata["test_cases"]],
        "waiting_times": metadata["config"]["spectroscopy"]["waiting_times"],
        "representative_case": args.representative_case,
        "representative_waiting_time_actual": float(arrays["waiting_times"][int(np.argmin(
            np.abs(arrays["waiting_times"]-args.waiting_time)))]),
        "timing_uncertainty": "IQR from recorded repeated timing samples only when n >= 2; no error bars on deterministic spectral errors",
        "parallel_transport_guardrail": "PT panels show pathway-frame geometry only, not spectral prediction.",
        "figures": selected,
    }
    provenance_path = args.output_dir/"figure_provenance.json"
    if provenance_path.exists():
        try:
            previous = json.loads(provenance_path.read_text(encoding="utf-8"))
            same_source = (previous.get("source_sha256") == hashes
                           and previous.get("representative_case") == args.representative_case
                           and previous.get("representative_waiting_time_actual")
                           == provenance["representative_waiting_time_actual"])
            if same_source:
                provenance["figures"] = list(dict.fromkeys(previous.get("figures", []) + selected))
        except (OSError, ValueError, TypeError):
            pass
    provenance_path.write_text(json.dumps(provenance,indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "figures": provenance["figures"],
                      "case_count": len(metadata["test_cases"]),
                      "waiting_times": provenance["waiting_times"]}, indent=2))


if __name__ == "__main__":
    main()
