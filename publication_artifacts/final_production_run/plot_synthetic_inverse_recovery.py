#!/usr/bin/env python3
"""Make publication figures from a completed synthetic inverse-recovery run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, output: Path, stem: str):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output/f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output/f"{stem}.svg", bbox_inches="tight")
    fig.savefig(output/f"{stem}.png", dpi=360, bbox_inches="tight")
    plt.close(fig)


def _errors(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.linalg.norm(prediction-target, axis=(-2, -1))/np.maximum(
        np.linalg.norm(target, axis=(-2, -1)), 1e-14
    )


def make_figures(results_dir: Path, output_dir: Path):
    metadata = json.loads((results_dir/"inverse_recovery.json").read_text(encoding="utf-8"))
    manifest = json.loads(Path(metadata["manifest"]).read_text(encoding="utf-8"))
    with np.load(results_dir/"inverse_recovery_arrays.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    path = data["accepted_path_parameters"]
    names = data["parameter_order"].tolist()
    labels = {
        "J_12": r"$J_{12}$",
        "k_12": r"$k_{12}$",
        "gamma_phi_1": r"$\gamma_{\phi,1}$",
        "gamma_phi_2": r"$\gamma_{\phi,2}$",
    }
    truth = np.asarray([metadata["truth_parameters"][name] for name in names])
    start = np.asarray([metadata["initial_parameters"][name] for name in names])
    iterations = np.arange(len(path))
    target = data["observed_spectra"]
    residuals = {
        "Direct model at accepted parameters": _errors(data["direct_path_spectra"], target),
        "Local third-order SAKE proposal": _errors(data["sake_local_path_spectra"], target),
        "SAKE weights from common start": _errors(data["sake_common_start_spectra"], target),
        "PT weights from common start": _errors(data["pt_common_start_spectra"], target),
        "Local PT step prediction": _errors(data["pt_local_step_spectra"], target),
        "Direct projection into initial basis": _errors(data["exact_projection_spectra"], target),
    }
    residuals = {key: np.linalg.norm(value, axis=1)/np.sqrt(value.shape[1])
                 for key, value in residuals.items()}

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
                         "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.1), layout="constrained")
    cmap = plt.get_cmap("viridis")
    colors = [cmap(x) for x in np.linspace(.08, .92, max(len(path)-1, 1))]
    axes[0, 0].plot(path[:, 0], path[:, 1], color="0.55", lw=1.2, zorder=1)
    for index, point in enumerate(path):
        axes[0, 0].scatter(point[0], point[1], s=44, color=(colors[min(index-1, len(colors)-1)]
                            if index else "#355C7D"), edgecolor="white", linewidth=.6, zorder=3)
    axes[0, 0].scatter([truth[0]], [truth[1]], marker="*", s=130, color="#C44E52",
                       edgecolor="white", linewidth=.7, zorder=4, label="Synthetic truth")
    axes[0, 0].set_xlabel(labels[names[0]])
    axes[0, 0].set_ylabel(labels[names[1]])
    axes[0, 0].set_title("A · Accepted parameter path", loc="left", fontweight="bold")
    axes[0, 0].legend(frameon=False, loc="best")
    axes[0, 0].annotate("start", path[0, :2], xytext=(5, 8), textcoords="offset points", fontsize=7)
    axes[0, 0].annotate("recovered", path[-1, :2], xytext=(9, -16), textcoords="offset points", fontsize=7)

    axes[0, 1].plot(path[:, 2], path[:, 3], color="0.55", lw=1.2, zorder=1)
    for index, point in enumerate(path):
        axes[0, 1].scatter(point[2], point[3], s=44, color=(colors[min(index-1, len(colors)-1)]
                            if index else "#355C7D"), edgecolor="white", linewidth=.6, zorder=3)
    axes[0, 1].scatter([truth[2]], [truth[3]], marker="*", s=130, color="#C44E52",
                       edgecolor="white", linewidth=.7, zorder=4, label="Synthetic truth")
    axes[0, 1].set_xlabel(labels[names[2]])
    axes[0, 1].set_ylabel(labels[names[3]])
    axes[0, 1].set_title("B · Dephasing-control path", loc="left", fontweight="bold")
    axes[0, 1].annotate("start", path[0, 2:], xytext=(5, 8), textcoords="offset points", fontsize=7)
    axes[0, 1].annotate("recovered", path[-1, 2:], xytext=(9, -16), textcoords="offset points", fontsize=7)

    scale = np.maximum(np.abs(truth-start), np.asarray(manifest["control_scales"]))
    for index, name in enumerate(names):
        axes[1, 0].plot(iterations, (path[:, index]-start[index])/scale[index], "o-",
                        ms=3.5, label=labels[name])
        axes[1, 0].axhline((truth[index]-start[index])/scale[index], color="0.75",
                           lw=.7, ls=":")
    axes[1, 0].set_xlabel("Accepted update")
    axes[1, 0].set_ylabel("Scaled displacement from initial guess")
    axes[1, 0].set_title("C · Parameter updates", loc="left", fontweight="bold")
    axes[1, 0].legend(frameon=False, ncol=2)

    style = {
        "Direct model at accepted parameters": ("#222222", "o-"),
        "Local third-order SAKE proposal": ("#4C78A8", "s--"),
        "SAKE weights from common start": ("#2A7F62", "^-"),
        "PT weights from common start": ("#C06C84", "D-"),
        "Local PT step prediction": ("#9467BD", "v-"),
        "Direct projection into initial basis": ("#E09F3E", "x:"),
    }
    for label, values in residuals.items():
        color, fmt = style[label]
        axes[1, 1].semilogy(iterations, np.maximum(values, 1e-14), fmt,
                            color=color, ms=3.5, label=label)
    axes[1, 1].set_xlabel("Accepted update")
    axes[1, 1].set_ylabel("Relative complex spectral residual")
    axes[1, 1].set_title("D · Prediction and direct-validation errors", loc="left", fontweight="bold")
    axes[1, 1].legend(frameon=False, fontsize=6.5)
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.suptitle("Synthetic inverse recovery from a wrong initial model", fontweight="bold")
    fig.text(.5, -.015,
             f"Truth case={metadata['truth_case']}; waiting times={metadata['waiting_times']}; "
             f"noise={metadata['noise_fraction_of_target_rms']:.3g} RMS. "
             "SAKE proposes updates; direct spectra control acceptance; PT follows the accepted path.",
             ha="center", fontsize=8)
    _save(fig, output_dir, "figure7_inverse_recovery_trajectory")

    # Common-start component weights, resolved by RP/NRP sector and method.
    map_data = {
        "SAKE": data["sake_common_start_maps"],
        "PT": data["pt_common_start_maps"],
    }
    selected_t = int(np.argmin(np.abs(data["waiting_times"]-1.0)))
    labels_by_sector = metadata.get("pathway_labels_by_time_sector", {}).get(str(selected_t), {})
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.0), sharex=True)
    fig.subplots_adjust(top=.80, bottom=.12, left=.075, right=.99, wspace=.16, hspace=.34)
    sectors = manifest["spectroscopy"]["sectors"]
    palette = plt.get_cmap("tab10").colors
    weight_handles = None
    weight_labels = None
    for sector_index, sector in enumerate(sectors):
        for method_index, method in enumerate(("SAKE", "PT")):
            ax = axes[sector_index, method_index]
            matrix_path = map_data[method][:, selected_t, sector_index]
            channel_count = matrix_path.shape[-1]
            pathway_names = labels_by_sector.get(
                sector, [f"{sector} basis {channel+1}" for channel in range(channel_count)]
            )
            for i in range(channel_count):
                for j in range(channel_count):
                    if i == j:
                        continue
                    pathway_label = f"{i+1} $\\leftarrow$ {j+1}"
                    line, = ax.plot(iterations, np.abs(matrix_path[:, i, j]), "o-", ms=2.8,
                                    lw=1.0, color=palette[i*channel_count+j], label=pathway_label)
                    if weight_handles is None:
                        weight_handles, weight_labels = [], []
                    if method_index == 0 and sector_index == 0:
                        weight_handles.append(line); weight_labels.append(pathway_label)
            ax.set_title(f"{sector} · {method}", loc="left", fontweight="bold")
            ax.set_ylabel("Off-diagonal coefficient magnitude")
            ax.grid(alpha=.2)
            ax.set_xticks(iterations)
            if sector_index == len(sectors)-1:
                ax.set_xlabel("Accepted update")
    fig.legend(weight_handles, weight_labels, loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(.5, .93))
    fig.suptitle("Common-start pathway mixing along inverse recovery", fontweight="bold", y=.985)
    fig.text(.5, -.01,
             "A maps endpoint pathway columns into the initial raw pathway basis; off-diagonal entries quantify pathway mixing. "
             "The plotted coefficients are reduced pathway weights, not the 16 individual Liouville-vector components.",
             ha="center", fontsize=8)
    _save(fig, output_dir, "figure8_common_start_pathway_mixing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    make_figures(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
