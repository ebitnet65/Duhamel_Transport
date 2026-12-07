#!/usr/bin/env python3
"""Render the geodesic-constrained synthetic inverse-recovery comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(fig, out: Path, stem: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out/f"{stem}.svg", bbox_inches="tight")
    fig.savefig(out/f"{stem}.png", dpi=360, bbox_inches="tight")
    plt.close(fig)


def make_figure(results_dir: Path, original_dir: Path, out: Path):
    meta = json.loads((results_dir/"geodesic_inverse_recovery.json").read_text())
    base = json.loads((original_dir/"inverse_recovery.json").read_text())
    with np.load(results_dir/"geodesic_inverse_recovery_arrays.npz") as z:
        data = {k: z[k] for k in z.files}
    with np.load(original_dir/"inverse_recovery_arrays.npz") as z:
        old = {k: z[k] for k in z.files}
    qg = data["geodesic_lambda"]
    ql = data["linear_lambda"]
    qs = old["accepted_path_lambda"]
    qtruth = old["truth_lambda"]
    names = old["parameter_order"].tolist()
    scales = np.asarray(base["control_scales"])
    labels = [r"$J_{12}$", r"$k_{12}$", r"$\gamma_{\phi,1}$", r"$\gamma_{\phi,2}$"]
    frac_g = np.linspace(0, 1, len(qg))
    frac_s = np.linspace(0, 1, len(qs))
    param_g = np.asarray([[base["initial_parameters"][n] + scales[i]*q[i]
                           for i,n in enumerate(names)] for q in qg])
    param_s = np.asarray([[base["initial_parameters"][n] + scales[i]*q[i]
                           for i,n in enumerate(names)] for q in qs])
    truth = np.asarray([base["truth_parameters"][n] for n in names])

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
                         "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0), layout="constrained")
    ax = axes[0,0]
    ax.plot(param_s[:,0], param_s[:,1], "o-", color="#9b9b9b", ms=3.2, lw=1.1,
            label="SAKE accepted route")
    ax.plot(param_g[:,0], param_g[:,1], "o-", color="#1b7f79", ms=3.5, lw=1.8,
            label="Physical-metric geodesic")
    ax.plot(param_g[0,0], param_g[0,1], marker="o", ms=7, color="#355C7D", label="Initial model")
    ax.plot(param_g[-1,0], param_g[-1,1], marker="*", ms=12, color="#C44E52", label="Recovered endpoint")
    ax.set_xlabel(labels[0]+" (eV)"); ax.set_ylabel(labels[1]+" (ps$^{-1}$)")
    ax.set_title("A · Coherent coupling / transfer", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=6.7)

    ax=axes[0,1]
    ax.plot(param_s[:,2], param_s[:,3], "o-", color="#9b9b9b", ms=3.2, lw=1.1,
            label="SAKE accepted route")
    ax.plot(param_g[:,2], param_g[:,3], "o-", color="#1b7f79", ms=3.5, lw=1.8,
            label="Physical-metric geodesic")
    ax.plot(param_g[-1,2], param_g[-1,3], marker="*", ms=12, color="#C44E52")
    ax.set_xlabel(labels[2]+" (ps$^{-1}$)"); ax.set_ylabel(labels[3]+" (ps$^{-1}$)")
    ax.set_title("B · Local site dephasing", loc="left", fontweight="bold")

    ax=axes[1,0]
    for i,label in enumerate(labels):
        # Plot controls rather than physical units to compare paths on one scale.
        ax.plot(frac_s, qs[:,i], "--", color=f"C{i}", alpha=.45, lw=1)
        ax.plot(frac_g, qg[:,i], "o-", color=f"C{i}", ms=2.8, lw=1.1, label=label)
    ax.set_xlabel("Fractional path progress"); ax.set_ylabel(r"Scaled control $q_\mu$")
    ax.set_title("C · Geodesic controls (solid) vs SAKE route (dashed)", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=2)

    ax=axes[1,1]
    egeo=np.asarray(meta["relative_direct_spectral_error_along_geodesic"])
    elin=np.asarray(meta["relative_direct_spectral_error_along_linear_path"])
    ax.semilogy(frac_g,egeo,"o-",color="#1b7f79",ms=3.4,label="Geodesic path")
    ax.semilogy(np.linspace(0,1,len(elin)),elin,"s--",color="#E09F3E",ms=3.1,label="Coordinate straight path")
    ax.axhline(base["relative_spectral_error_recovered_direct"],color="0.3",lw=.8,ls=":",label="Endpoint residual")
    ax.set_xlabel("Fractional route progress"); ax.set_ylabel("Relative complex spectral residual")
    ax.set_title("D · Direct spectra along endpoint-fixed routes", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    for a in axes.flat: a.grid(alpha=.2)
    fig.suptitle("Recovered-model path constrained to a physical-model geodesic", fontweight="bold")
    fig.text(.5,-.012,
        f"Same recovered endpoint and noisy target; metric energy decreases by "
        f"{meta['relative_energy_reduction']*100:.2f}% relative to the coordinate-straight route. "
        "Parallel transport diagnostics were evaluated along the geodesic.",
        ha="center",fontsize=7.8)
    save(fig,out,"figure9_geodesic_inverse_recovery")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir",type=Path,required=True)
    p.add_argument("--inverse-results-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    make_figure(a.results_dir,a.inverse_results_dir,a.output_dir)


if __name__=="__main__": main()
