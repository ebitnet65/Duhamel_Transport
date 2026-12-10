#!/usr/bin/env python3
"""Plot the noisy DQC inverse benchmark and its linear-only control."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
import numpy as np

from run_dqc_correlation_recovery import Experiment, SCALE, START, fit

HERE = Path(__file__).resolve().parent
ABS_CMAP = LinearSegmentedColormap.from_list(
    "white_blue_yellow_red",
    ["#ffffff", "#edf5f8", "#a8cfe1", "#3182bd", "#2166ac",
     "#f4e36e", "#f28e2b", "#c51b29"],
)


def main(*, joint_only=False):
    data = json.loads((HERE / "results/dqc_correlation_recovery.json").read_text())
    scale = data["gamma_scale"]
    start = data["start_q"]
    noisy = [row for row in data["runs"] if row["noise_rms_fraction"] == 0.01]
    case = data["runs"][data["landscape_case"]]
    routes = {method: np.array(case["linear+dqc"][method]["accepted_path"])
              for method in ("SAKE", "SAKE-DT")}
    with np.load(HERE / "results/dqc_correlation_recovery.npz") as arrays:
        gamma = arrays["landscape_gamma"]
        correlation = arrays["landscape_xi"]
        linear = arrays["landscape_linear_squared_residual"]
        dqc = arrays["landscape_dqc_squared_residual"]
    surfaces = (np.broadcast_to(linear, dqc.shape), (linear + dqc) / 2)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    if joint_only:
        fig, axis = plt.subplots(figsize=(3.75, 3.12), layout="constrained")
        axes = [axis]
        color = None
        panels = [(axis, surfaces[1], "Joint fit: linear absorption and DQC")]
    else:
        fig = plt.figure(figsize=(10.4, 3.45), layout="constrained")
        grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.055, 1.04])
        axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
        color = fig.add_subplot(grid[0, 2])
        recovery = fig.add_subplot(grid[0, 3])
        panels = list(zip(axes, surfaces, ("a   Linear absorption", "b   Linear + DQC"), strict=True))
    joint_axis = axes[-1]
    truth_gamma, truth_xi = case["truth_q"]
    for ax, surface, title in panels:
        percent = 100 * np.sqrt(surface)
        image = ax.pcolormesh(gamma, correlation, percent, shading="auto",
                              cmap=ABS_CMAP, rasterized=True,
                              norm=PowerNorm(0.42, vmin=0, vmax=32))
        ax.contour(gamma, correlation, percent, levels=[2, 4, 8, 16, 24],
                   colors="#25313b", linewidths=0.45, alpha=0.55)
        ax.scatter(scale * truth_gamma, truth_xi, marker="*", color="#77e5ff",
                   edgecolors="#102736", linewidths=0.55, s=120, zorder=4)
        ax.scatter(scale * start[0], start[1], marker="x", color="black", s=48,
                   linewidths=1.65, zorder=6)
        ax.set(xlabel=r"Dephasing scale $\gamma$",
               xticks=[0.015, 0.025, 0.035], yticks=[-0.8, -0.4, 0, 0.4, 0.8])
        ax.set_title(title, loc="left", fontweight="bold", pad=9)
    axes[0].set_ylabel(r"Site-noise correlation $\xi$")
    if not joint_only:
        axes[1].tick_params(labelleft=False)
        axes[0].text(0.026, -0.69, r"Flat in $\xi$", ha="center", color="white",
                     bbox={"facecolor": "#1d1235", "edgecolor": "none", "pad": 3})
    for method, shade, marker, style in (
        ("SAKE", "#8cf0ff", "o", "-"), ("SAKE-DT", "#cbf681", "s", "--")
    ):
        route = routes[method]
        joint_axis.plot(scale * route[:, 0], route[:, 1], linestyle=style,
                     color=shade, linewidth=1.5, marker=marker, markersize=3.2,
                     markeredgecolor="#17222b", markeredgewidth=0.45,
                     markevery=range(1, len(route)-1), zorder=3, label=method)
    handles = [
        Line2D([], [], marker="*", linestyle="", color="#77e5ff", markersize=9, label="Truth"),
        Line2D([], [], marker="x", linestyle="", color="black", markersize=6, label="Start"),
    ]
    handles.extend(joint_axis.get_legend_handles_labels()[0])
    legend = joint_axis.legend(handles=handles, loc="lower right", fontsize=7,
                           facecolor="white", edgecolor="#e2dbe9")
    legend.get_frame().set_alpha(0.95)
    fig.colorbar(image, cax=color, ax=joint_axis, ticks=[1, 4, 8, 16, 32],
                 label="Relative spectral residual (%)", extend="max")

    if not joint_only:
        xi_true = [row["truth_q"][1] for row in noisy]
        recovery.plot([-0.73, 0.73], [-0.73, 0.73], "--", color="#9998a1", lw=1)
        recovery.axhline(0, color="#e6e4e9", lw=1)
        recovery.scatter(xi_true, [row["linear"]["SAKE"]["q"][1] for row in noisy],
                         marker="x", color="#777780", label="Linear only (SAKE)", zorder=3)
        for method, marker, size, shade in (
            ("SAKE", "o", 61, "#227c9d"), ("SAKE-DT", "+", 43, "#c34d48")
        ):
            fitted = [row["linear+dqc"][method]["q"][1] for row in noisy]
            recovery.scatter(xi_true, fitted, marker=marker, s=size, color=shade,
                             label=f"Joint {method}", zorder=4,
                             **({"facecolors": "none", "edgecolors": shade} if marker == "o" else {}))
        recovery.set(xlabel=r"True $\xi$", ylabel=r"Recovered $\xi$",
                     xlim=(-0.73, 0.73), ylim=(-0.73, 0.73),
                     xticks=[-0.6, 0, 0.6], yticks=[-0.6, 0, 0.6])
        recovery.set_title("c   Correlation recovery", loc="left", fontweight="bold", pad=9)
        recovery.legend(fontsize=7, loc="upper left", frameon=False, handletextpad=0.35)
    name = "dqc_joint_fit_trajectories" if joint_only else "dqc_correlation_trajectories"
    out = HERE / "figures" / name
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=250, facecolor="white")


if __name__ == "__main__":
    import sys

    main(joint_only="--joint-only" in sys.argv[1:])
