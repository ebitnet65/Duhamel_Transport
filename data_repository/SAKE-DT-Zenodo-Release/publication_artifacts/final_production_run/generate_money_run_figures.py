#!/usr/bin/env python3
"""Generate publication figures from the matched dimer transport benchmark.

Figure 4 uses the archived SAKE/direct spectra and reconstructs a matched
parallel-transport spectrum by applying the saved PT coefficient map to the
same reference pathway signals. Figure 5 visualizes the shared control-space
route and distinguishes PT path nodes from the SAKE endpoint expansion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "publication_artifacts/final_production_run/results/full_run"
DEFAULT_OUTPUT = ROOT / "publication_artifacts/final_production_run/figures/full_run"

COLORS = ["#355C7D", "#C06C84", "#6C9A8B", "#E09F3E", "#7A6FA8",
          "#4D908E", "#B56576", "#577590", "#9C6644"]
ORDER_COLORS = {1: "#4C78A8", 2: "#F2A541", 3: "#2A7F62"}

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


def _pt_reconstruction_sweep(metadata, arrays, refinement: int = 8):
    """Apply saved PT maps to reference RP/NRP pathway signals over the run.

    PT produces a map between orthonormal polar-frame coordinates. Convert it
    to the raw pathway coordinates used by the reference signals first. For
    raw frames ``F=QH`` and aligned endpoint ``Q_target T_PT``, the map is
    ``A = H0^{-1} T_PT^† H_target``; the target signal uses ``A @ 1``.
    """
    import Liouville_transport_general as general
    from exciton_dimer_model import exciton_dimer_model
    from fit_v_system_transport_signal import pathway_signal_grid, pathway_state_grid_matrix

    config = metadata["config"]
    spec = config["spectroscopy"]
    omega = arrays["omega_grid"]
    ref = dict(config["reference_parameters"])
    ref["temperature"] = 1.0 / ref.pop("beta_12")
    controls = tuple(general.ControlSpec(name=name, reference_value=ref[name], scale=scale)
                     for name, scale in zip(config["parameter_order"], config["control_scales"], strict=True))
    pmap = general.ParameterMap(reference_params=ref, controls=controls)
    model = exciton_dimer_model()
    n_case = len(metadata["test_cases"])
    n_time = len(arrays["waiting_times"])
    spectra = {sector: np.empty((n_case, n_time, len(omega), len(omega)), dtype=complex)
               for sector in spec["sectors"]}
    coefficient_maps = np.empty((n_case, n_time, len(spec["sectors"]), 3, 3), dtype=complex)
    state_projection_errors = np.empty((n_case, n_time, len(spec["sectors"])), dtype=float)
    for time_index, t2_value in enumerate(arrays["waiting_times"]):
        t2 = float(t2_value)
        reference_signals_by_sector = {}
        reference_frames_by_sector = {}
        reference_metric_factors = {}
        pathways_by_sector = {}
        pathway_counts = {}
        for sector_index, sector in enumerate(spec["sectors"]):
            candidates = general.canonical_pathways((sector,))
            state_matrix = pathway_state_grid_matrix(
                model, pmap, pmap.zero(), omega, omega, candidates,
                tau2=t2, eta=float(spec["eta"])
            )
            indices, _labels, _residuals = general.select_independent_columns(
                state_matrix, [item.label for item in candidates],
                rtol=float(config["transport"]["pathway_basis_rtol"]),
            )
            pathways = [candidates[index] for index in indices]
            pathway_counts[sector] = len(pathways)
            pathways_by_sector[sector] = pathways
            reference_frames_by_sector[sector] = pathway_state_grid_matrix(
                model, pmap, pmap.zero(), omega, omega, pathways,
                tau2=t2, eta=float(spec["eta"])
            )
            _u0, _s0, vh0 = np.linalg.svd(reference_frames_by_sector[sector], full_matrices=False)
            reference_metric_factors[sector] = (
                vh0.conj().T @ np.diag(_s0) @ vh0
            )
            reference_signals_by_sector[sector] = pathway_signal_grid(
                model, pmap, pmap.zero(), omega, omega, pathways,
                tau2=t2, eta=float(spec["eta"])
            )
        for case_index in range(n_case):
            displacement = np.asarray(metadata["test_cases"][case_index]["scaled_displacement"], dtype=float)
            for sector_index, sector in enumerate(spec["sectors"]):
                prefix = f"case_{case_index:02d}_t_{time_index:02d}_{sector}_r_{refinement}_transport_"
                transport = arrays[prefix+"real"] + 1j*arrays[prefix+"imag"]
                if transport.shape != (pathway_counts[sector], pathway_counts[sector]):
                    raise ValueError(f"PT map/basis shape mismatch for {sector}: {transport.shape}")
                endpoint_frame = pathway_state_grid_matrix(
                    model, pmap, displacement, omega, omega,
                    pathways_by_sector[sector],
                    tau2=t2, eta=float(spec["eta"])
                )
                # PT acts in the orthonormal polar-frame gauge Q, while the
                # pathway signal vector is in the raw basis F=QH. Convert the
                # frame map back to raw reference-pathway coordinates first.
                _ut, st, vht = np.linalg.svd(endpoint_frame, full_matrices=False)
                endpoint_metric_factor = vht.conj().T @ np.diag(st) @ vht
                raw_map = np.linalg.solve(
                    reference_metric_factors[sector],
                    transport.conj().T @ endpoint_metric_factor,
                )
                coefficient_maps[case_index, time_index, sector_index] = raw_map
                reconstructed_frame = reference_frames_by_sector[sector] @ raw_map
                state_projection_errors[case_index, time_index, sector_index] = float(
                    np.linalg.norm(endpoint_frame-reconstructed_frame)
                    / max(np.linalg.norm(endpoint_frame), 1e-14)
                )
                coefficients = raw_map @ np.ones(pathway_counts[sector], dtype=complex)
                spectra[sector][case_index, time_index] = (
                    reference_signals_by_sector[sector] @ coefficients
                ).reshape(len(omega), len(omega))
    spectra["combined"] = spectra["RP"] + spectra["NRP"]
    spectra["raw_coefficient_maps"] = coefficient_maps
    spectra["state_projection_errors"] = state_projection_errors
    return spectra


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


def figure_representative_spectrum(metadata, arrays, out: Path, case_id: str, waiting_time: float,
                                   pt_sweep):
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
    pt = pt_sweep["combined"][ci, ti]
    signed_lim = float(max(np.max(np.abs(direct.real)), np.max(np.abs(direct.imag)),
                           np.max(np.abs(sake.real)), np.max(np.abs(sake.imag)),
                           np.max(np.abs(pt.real)), np.max(np.abs(pt.imag))))
    magnitude_lim = float(max(np.max(np.abs(direct)), np.max(np.abs(sake)), np.max(np.abs(pt))))
    fig, axes = plt.subplots(3, 3, figsize=(12.2, 10.0), layout="constrained")
    row_specs = (("Synthetic target", direct), ("SAKE · order 3", sake),
                 ("Parallel transport · 8 segments", pt))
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
    err_sake = row["sake"]["order_3"]["spectrum_error_vs_direct"]
    err_pt = float(np.linalg.norm(pt-direct)/max(np.linalg.norm(direct), 1e-14))
    np.savez_compressed(out/"figure4_representative_complex_spectrum_data.npz",
                        omega_grid=omega, target_synthetic=direct, sake_order3=sake,
                        parallel_transport_refinement8=pt,
                        sake_residual=sake-direct, parallel_transport_residual=pt-direct,
                        pt_raw_pathway_coefficient_maps=pt_sweep["raw_coefficient_maps"][ci, ti],
                        pt_state_projection_errors=pt_sweep["state_projection_errors"][ci, ti])
    (out/"figure4_representative_complex_spectrum_metrics.json").write_text(
        json.dumps({"case_id": case_id, "waiting_time": t2, "frequency_points": int(len(omega)),
                    "sake_order": 3, "parallel_transport_refinement": 8,
                    "relative_complex_l2_error_sake": float(err_sake),
                    "relative_complex_l2_error_parallel_transport": err_pt,
                    "target_definition": "direct combined RP+NRP synthetic spectrum",
                    "parallel_transport_definition": "reference RP/NRP signals contracted with the PT map converted from orthonormal polar-frame coordinates to raw pathway coordinates",
                    "pt_state_projection_errors": pt_sweep["state_projection_errors"][ci, ti].tolist()},
                   indent=2)+"\n", encoding="utf-8")
    fig.suptitle(f"Matched complex-spectrum reconstructions\n"
                 f"{case_id.replace('_',' ')}, $t_2={t2:g}$, relative errors: SAKE-3={err_sake:.3e}, PT-8={err_pt:.3e}",
                 fontweight="bold")
    fig.text(.5, -.012,
             "Target is the direct synthetic experiment. SAKE uses the third-order Duhamel map; PT converts its "
             "refinement-8 polar-frame map to raw pathway coordinates before contraction. Shared component scales.",
             ha="center", fontsize=8)
    _save(fig, out, "figure4_representative_complex_spectrum")


def figure_all_case_spectral_errors(metadata, arrays, out: Path, pt_sweep):
    """Compare third-order SAKE and PT reconstruction errors on all cases."""
    case_ids = [case["case_id"] for case in metadata["test_cases"]]
    times = np.asarray(arrays["waiting_times"], dtype=float)
    direct = np.stack([
        np.stack([arrays[f"case_{ci:02d}_t_{ti:02d}_direct_combined"] for ti in range(len(times))])
        for ci in range(len(case_ids))
    ])
    sake = np.stack([
        np.stack([arrays[f"case_{ci:02d}_t_{ti:02d}_sake_order3"] for ti in range(len(times))])
        for ci in range(len(case_ids))
    ])
    denominator = np.maximum(np.linalg.norm(direct, axis=(-2, -1)), 1e-14)
    sake_error = np.linalg.norm(sake-direct, axis=(-2, -1))/denominator
    pt_error = np.linalg.norm(pt_sweep["combined"]-direct, axis=(-2, -1))/denominator
    np.savez_compressed(out/"figure6_all_case_spectral_error_data.npz",
                        case_ids=np.asarray(case_ids), waiting_times=times,
                        relative_complex_l2_error_sake_order3=sake_error,
                        relative_complex_l2_error_pt_refinement8=pt_error,
                        pt_spectra=pt_sweep["combined"],
                        pt_raw_pathway_coefficient_maps=pt_sweep["raw_coefficient_maps"],
                        pt_state_projection_errors=pt_sweep["state_projection_errors"])
    fig, axes = plt.subplots(1, len(times), figsize=(13.2, 5.2), sharey=True)
    fig.subplots_adjust(top=.79, bottom=.27, left=.075, right=.99, wspace=.08)
    x = np.arange(len(case_ids))
    width = .38
    legend_handles = None
    for ti, ax in enumerate(axes):
        sake_bars = ax.bar(x-width/2, sake_error[:, ti], width, label="SAKE order 3", color="#2A7F62")
        pt_bars = ax.bar(x+width/2, pt_error[:, ti], width, label="Parallel transport, 8 segments",
                         color="#C06C84")
        if legend_handles is None:
            legend_handles = (sake_bars[0], pt_bars[0])
        ax.set_yscale("log")
        ax.set_title(f"$t_2={times[ti]:g}$")
        ax.set_xticks(x, case_ids, rotation=55, ha="right")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Relative complex $L^2$ error vs synthetic target")
    fig.legend(legend_handles, ("SAKE order 3", "Parallel transport, 8 segments"),
               frameon=False, loc="upper center", bbox_to_anchor=(.5, .94), ncol=2)
    fig.suptitle("Matched spectral reconstruction error across the full test set",
                 fontweight="bold", y=.99)
    _save(fig, out, "figure6_all_case_spectral_errors")


def figure_parameter_trajectory(metadata, out: Path, case_id: str):
    """Show the common reference-to-target route and each method's sampling."""
    cases = metadata["test_cases"]
    case_ids = [case["case_id"] for case in cases]
    if case_id not in case_ids:
        raise ValueError(f"Representative case {case_id!r} absent; choose from {case_ids}")
    case = cases[case_ids.index(case_id)]
    config = metadata["config"]
    parameter_names = config["parameter_order"]
    reference = config["reference_parameters"]
    displacement = np.asarray(case["scaled_displacement"], dtype=float)
    scales = np.asarray(config["control_scales"], dtype=float)
    target_values = np.asarray([reference[name] for name in parameter_names]) + scales*displacement
    start_values = np.asarray([reference[name] for name in parameter_names])
    fraction = np.linspace(0.0, 1.0, 101)
    path_values = start_values[None, :] + fraction[:, None]*(target_values-start_values)[None, :]
    pt_nodes = np.linspace(0.0, 1.0, 9)
    np.savez_compressed(out/"figure5_shared_parameter_route_data.npz",
                        parameter_order=np.asarray(parameter_names), path_fraction=fraction,
                        path_parameters=path_values, pt_node_fractions=pt_nodes,
                        initial_parameters=start_values, target_parameters=target_values,
                        scaled_displacement=displacement, control_scales=scales)
    names = {
        "J_12": r"$J_{12}$",
        "k_12": r"$k_{12}$",
        "gamma_phi_1": r"$\gamma_{\phi,1}$",
        "gamma_phi_2": r"$\gamma_{\phi,2}$",
    }
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), layout="constrained")
    for index, ax in enumerate(axes.flat):
        name = parameter_names[index]
        ax.plot(fraction, path_values[:, index], color="#355C7D", lw=2)
        ax.scatter(pt_nodes, start_values[index] + pt_nodes*(target_values[index]-start_values[index]),
                   s=17, color="#C06C84", zorder=3, label="PT nodes (8 segments)")
        ax.scatter([1.0], [target_values[index]], marker="D", s=36, color="#2A7F62", zorder=4,
                   label="SAKE order-3 endpoint")
        ax.scatter([0.0], [start_values[index]], marker="o", s=28, color="#355C7D", zorder=4,
                   label="Reference / initial guess")
        ax.set_ylabel(names.get(name, name))
        ax.set_xlabel("Path fraction $s$")
        ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, 1.06))
    fig.suptitle(f"Shared parameter-space route: reference to {case_id.replace('_',' ')}",
                 fontweight="bold")
    fig.text(.5, -.01,
             "Both methods use the same straight route in scaled controls. PT composes local maps at path nodes; "
             "SAKE evaluates its third-order expansion at the endpoint (it does not trace a separate route).",
             ha="center", fontsize=8)
    _save(fig, out, "figure5_shared_parameter_route")


def main(argv=None, *, selected_figure=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--representative-case", default="mixed_same_sign")
    parser.add_argument("--waiting-time", type=float, default=1.0)
    parser.add_argument("--figure", choices=("all", "figure1", "figure1b", "figure2", "figure3", "figure4", "figure5", "figure6"),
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
    selected = ("figure1", "figure1b", "figure2", "figure3", "figure4", "figure5", "figure6") if args.figure == "all" else (args.figure,)
    pt_sweep = (_pt_reconstruction_sweep(metadata, arrays, refinement=8)
                if any(name in selected for name in ("figure4", "figure6")) else None)
    generators = {
        "figure1": lambda: figure_sake_convergence(metadata, args.output_dir),
        "figure1b": lambda: figure_sake_internal_convergence(metadata, args.output_dir),
        "figure2": lambda: figure_pt_refinement(metadata, args.output_dir, args.waiting_time),
        "figure3": lambda: figure_timing(metadata, args.output_dir, args.waiting_time),
        "figure4": lambda: figure_representative_spectrum(metadata, arrays, args.output_dir,
                                                            args.representative_case, args.waiting_time, pt_sweep),
        "figure5": lambda: figure_parameter_trajectory(metadata, args.output_dir,
                                                         args.representative_case),
        "figure6": lambda: figure_all_case_spectral_errors(metadata, arrays, args.output_dir,
                                                             pt_sweep),
    }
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
        "parallel_transport_spectrum": "Figure 4 converts the saved refinement-8 polar-frame map to raw pathway coordinates before contracting the reference signals used by SAKE.",
        "parameter_trajectory_guardrail": "The SAKE and PT calculations share a straight route; PT samples/composes along it, while SAKE evaluates an endpoint expansion.",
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
