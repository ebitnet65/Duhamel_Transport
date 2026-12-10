#!/usr/bin/env python3
"""Explore a fixed-t2 DQC excitation-emission map for the correlated dimer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION = ROOT / "publication_artifacts" / "final_production_run"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PRODUCTION))

from run_dqc_correlation_recovery import ETA, SCALE, Experiment
from exciton_dimer_model import one_exciton_summary


ABS_CMAP = LinearSegmentedColormap.from_list(
    "white_blue_yellow_red",
    [
        (0.00, "#ffffff"),
        (0.08, "#edf5f8"),
        (0.24, "#a8cfe1"),
        (0.42, "#3182bd"),
        (0.55, "#2166ac"),
        (0.68, "#f4e36e"),
        (0.84, "#f28e2b"),
        (1.00, "#c51b29"),
    ],
)


def dqc_at_fixed_t2(
    experiment: Experiment,
    gamma: float,
    xi: float,
    omega1: np.ndarray,
    omega3: np.ndarray,
    tau2: float,
) -> np.ndarray:
    """Sum phase-matched DQC pathways after FT in t1 and t3 only."""
    q = np.array([gamma / SCALE, xi], dtype=float)
    generator = experiment.generator(q)
    rho0 = experiment.rho
    propagation_t2 = experiment.model.U(generator, tau2)
    resolvents_t1 = [
        experiment.model.G(generator, -float(w), ETA) for w in omega1
    ]
    resolvents_t3 = [
        experiment.model.G(generator, -float(w), ETA) for w in omega3
    ]

    result = np.zeros((len(omega3), len(omega1)), dtype=complex)
    for j1, j2, j3 in experiment.paths:
        states_t1 = [g1 @ (j1 @ rho0) for g1 in resolvents_t1]
        states_t2 = [propagation_t2 @ (j2 @ state) for state in states_t1]
        states_t3_start = [j3 @ state for state in states_t2]
        for i3, g3 in enumerate(resolvents_t3):
            for i1, state in enumerate(states_t3_start):
                result[i3, i1] += experiment.detect @ (g3 @ state)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma", type=float, default=0.026)
    parser.add_argument("--xi", type=float, default=0.60)
    parser.add_argument("--tau2", type=float, default=1.0)
    parser.add_argument("--points", type=int, default=181)
    parser.add_argument("--frequency-min", type=float, default=0.82)
    parser.add_argument("--frequency-max", type=float, default=1.36)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    omega = np.linspace(args.frequency_min, args.frequency_max, args.points)
    experiment = Experiment()
    spectrum = dqc_at_fixed_t2(
        experiment, args.gamma, args.xi, omega, omega, args.tau2
    )
    magnitude = np.abs(spectrum)
    peak = float(np.max(magnitude))
    if not np.isfinite(peak) or peak <= 0 or not np.all(np.isfinite(spectrum)):
        raise ValueError("The computed DQC spectrum must be finite and nonzero.")
    normalized = magnitude / peak
    np.savez_compressed(
        args.output_dir / "dqc_fixed_t2_spectrum.npz",
        omega1=omega,
        omega3=omega,
        signal=spectrum,
        magnitude=normalized,
    )
    metadata = {
        "observable": "phase-matched DQC; Fourier transformed over t1 and t3",
        "fixed_double_quantum_time": args.tau2,
        "time_units": "model units",
        "gamma": args.gamma,
        "xi": args.xi,
        "coupling_J12": 0.036,
        "resolvent_broadening": ETA,
        "frequency_range": [float(omega[0]), float(omega[-1])],
        "frequency_points": int(args.points),
        "normalization": "absolute value divided by its maximum",
    }
    (args.output_dir / "dqc_fixed_t2_spectrum.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.4, 4.6), layout="constrained")
    levels = np.linspace(0.0, 1.0, 61)
    mesh1, mesh3 = np.meshgrid(omega, omega)
    cf = ax.contourf(mesh1, mesh3, normalized, levels=levels, cmap=ABS_CMAP)
    ax.contour(
        mesh1, mesh3, normalized, levels=np.arange(0.1, 1.0, 0.1),
        colors="#25313b", linewidths=0.45, alpha=0.7,
    )
    ax.set(
        xlabel=r"Excitation frequency, $\omega_1/\omega_0$",
        ylabel=r"Detection frequency, $\omega_3/\omega_0$",
        xlim=(omega[0], omega[-1]),
        ylim=(omega[0], omega[-1]),
        aspect="equal",
    )
    levels_e = one_exciton_summary(experiment.params)
    e_minus, e_plus = [item["energy"] for item in levels_e]
    e_f = (
        experiment.params["omega_1"]
        + experiment.params["omega_2"]
        + experiment.params["anharmonicity"]
    )
    state_colors = {e_minus: "#a34798", e_plus: "#238b45"}

    # Excitation transitions during t1.
    for energy, state, color in (
        (e_minus, r"$e_-$", state_colors[e_minus]),
        (e_plus, r"$e_+$", state_colors[e_plus]),
    ):
        ax.axvline(
            energy, color=color, linewidth=1.3,
            linestyle=(0, (4, 2)), alpha=0.9, zorder=3,
        )
        ax.annotate(
            rf"$g\to {state[1:-1]}$",
            xy=(energy, omega[-1] - 0.025),
            xytext=(energy, omega[-1] - 0.004),
            ha="center", va="bottom", color=color, fontsize=9.5,
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2},
            zorder=5,
        )

    # Detection transitions during t3: single-exciton and ESA frequencies.
    detections = [
        (e_minus, state_colors[e_minus], r"$e_-\leftrightarrow g$", "--"),
        (e_plus, state_colors[e_plus], r"$e_+\leftrightarrow g$", "--"),
        (e_f - e_minus, state_colors[e_minus], r"$f\leftrightarrow e_-$", ":"),
        (e_f - e_plus, state_colors[e_plus], r"$f\leftrightarrow e_+$", ":"),
    ]
    for energy, color, label, linestyle in detections:
        ax.axhline(
            energy, color=color, linewidth=1.2,
            linestyle=linestyle, alpha=0.9, zorder=3,
        )
        ax.annotate(
            "", xy=(omega[-1] - 0.035, energy),
            xytext=(omega[-1] - 0.006, energy),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2},
            zorder=5,
        )
        ax.text(
            omega[0] + 0.006, energy, label, color=color, fontsize=9,
            ha="left", va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.1},
            zorder=6,
        )
    ax.text(
        omega[0] + 0.006, omega[0] + 0.012,
        rf"$t_2$: $|f\rangle\langle g|$, $\omega_{{fg}}={e_f:.2f}$",
        color="#33424c", fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.2},
        zorder=6,
    )
    cb = fig.colorbar(cf, ax=ax, ticks=np.linspace(0.0, 1.0, 6), pad=0.025)
    cb.set_label(r"$|S_{\mathrm{DQC}}|/\max|S_{\mathrm{DQC}}|$")
    for suffix, kwargs in (("png", {"dpi": 320}), ("pdf", {})):
        fig.savefig(
            args.output_dir / f"dqc_fixed_t2_spectrum.{suffix}",
            bbox_inches="tight",
            **kwargs,
        )
    plt.close(fig)
    print(json.dumps(metadata, indent=2))
    print(f"Peak magnitude: {peak:.8g}")
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
