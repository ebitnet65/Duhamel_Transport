#!/usr/bin/env python3
"""Draw an audience-facing schematic of SAKE refinement and model geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
COLORS={"navy":"#27445d","blue":"#377eb8","green":"#16816d",
        "orange":"#d9822b","purple":"#8265a7","gray":"#59636e",
        "pale":"#f3f6f8","ink":"#1d2730"}


def box(ax,xy,w,h,text,fc,ec=None,fontsize=9,weight="normal"):
    patch=FancyBboxPatch(xy,w,h,boxstyle="round,pad=0.018,rounding_size=0.025",
                         fc=fc,ec=ec or COLORS["navy"],lw=1.1)
    ax.add_patch(patch)
    ax.text(xy[0]+w/2,xy[1]+h/2,text,ha="center",va="center",fontsize=fontsize,
            color=COLORS["ink"],fontweight=weight,linespacing=1.3)
    return patch


def arrow(ax,start,end,color=None,style="-|>",lw=1.4,connection="arc3"):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle=style,mutation_scale=12,
                                 color=color or COLORS["gray"],lw=lw,
                                 connectionstyle=connection))


def panel_fit(ax):
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    ax.set_title("A · How a model prediction is refined against a measured spectrum",
                 loc="left",fontweight="bold",fontsize=11,pad=9)
    xs=[.035,.235,.435,.635,.835]; w=.13; h=.30; y=.47
    texts=["Trial physical\nparameters\n$\\boldsymbol{\\lambda}$",
           "Hamiltonian +\nrelaxation and\ndephasing rates",
           "Density-matrix\ntime evolution\n$\\mathcal{L}(\\lambda)$",
           "RP + NRP\nthird-order\nresponse pathways",
           "Complex 2D\nprediction vs\ntarget data"]
    fills=["#eaf1f6","#eaf1f6","#e8f1f5","#e9f4ef","#fff3e5"]
    for x,t,fc in zip(xs,texts,fills,strict=True): box(ax,(x,y),w,h,t,fc,fontsize=8.0)
    for x in xs[:-1]: arrow(ax,(x+w+.006,y+h/2),(x+w+.060,y+h/2))
    ax.text(.5,.87,"Automatic differentiation supplies local response changes; Duhamel insertions place each change in the correct pulse interval.",
            ha="center",va="center",fontsize=8.6,color=COLORS["gray"])
    box(ax,(.31,.08),.38,.20,
        "Use the local derivatives to propose a parameter update.\nRecompute the full spectrum and accept it only if the weighted residual falls.",
        "#edf4f8",fontsize=8.1)
    arrow(ax,(.90,.44),(.68,.30),COLORS["orange"],connection="arc3,rad=-.10")
    arrow(ax,(.31,.18),(.10,.43),COLORS["orange"],connection="arc3,rad=-.22")
    ax.text(.79,.355,"spectral mismatch",ha="center",fontsize=7.4,color=COLORS["orange"])
    ax.text(.14,.33,"updated parameters",ha="center",fontsize=7.4,color=COLORS["orange"])


def panel_geometry(ax):
    ax.set_title("B · Segmented SAKE route and surface geodesic share endpoints",
                 loc="left",fontweight="bold",fontsize=11,pad=5)
    # Ellipsoidal hemisphere is a schematic embedding of a two-control model
    # manifold. Height is a drawing coordinate, not a third physical control.
    a, b, c = 1.25, 1.0, .72
    theta = np.linspace(0, np.pi/2, 36)
    phi = np.linspace(0, 2*np.pi, 72)
    TH, PH = np.meshgrid(theta, phi)
    X = a*np.sin(TH)*np.cos(PH)
    Y = b*np.sin(TH)*np.sin(PH)
    Z = c*np.cos(TH)
    ax.plot_surface(X, Y, Z, color="#a9c8d8", edgecolor="#7895a5",
                    linewidth=.22, alpha=.50, rstride=4, cstride=8,
                    antialiased=True, shade=True)

    def surface(q):
        q = np.asarray(q, dtype=float)
        x, y = q[..., 0], q[..., 1]
        radicand = np.maximum(0.0, 1.0-(x/a)**2-(y/b)**2)
        return np.stack((x, y, c*np.sqrt(radicand)), axis=-1)

    start = np.array([-1.00, -.45])
    target = np.array([.75, .55])
    sake_controls = np.array([start, [-.70, -.65], [-.35, -.75],
                              [.10, -.55], [.48, .70], [.73, .62], target])
    sake_xyz = surface(sake_controls)

    # Minimize the discrete path energy on the ellipsoid with fixed endpoints.
    # This produces an approximate surface geodesic for the schematic.
    def angles(q):
        x, y = q
        theta_q = np.arcsin(np.sqrt((x/a)**2+(y/b)**2))
        phi_q = np.arctan2(y/b, x/a)
        return theta_q, phi_q

    (th0, ph0), (th1, ph1) = angles(start), angles(target)
    dphi = (ph1-ph0+np.pi) % (2*np.pi)-np.pi
    ph1 = ph0+dphi
    nseg = 36
    t = np.linspace(0.0, 1.0, nseg+1)
    initial = np.column_stack((th0+(th1-th0)*t, ph0+(ph1-ph0)*t))
    def from_angles(values):
        th, ph = values[..., 0], values[..., 1]
        return np.stack((a*np.sin(th)*np.cos(ph),
                         b*np.sin(th)*np.sin(ph), c*np.cos(th)), axis=-1)

    def energy(flat):
        path_angles = initial.copy()
        path_angles[1:-1] = flat.reshape((-1, 2))
        xyz = from_angles(path_angles)
        steps = np.diff(xyz, axis=0)
        return nseg*np.sum(steps*steps)

    bounds = [(1e-5, np.pi/2-1e-5),
              (min(ph0, ph1)-.4, max(ph0, ph1)+.4)] * (nseg-1)
    optimized = minimize(energy, initial[1:-1].ravel(), method="L-BFGS-B",
                         bounds=bounds, options={"maxiter":1200,"ftol":1e-12})
    geodesic_angles = initial.copy()
    geodesic_angles[1:-1] = optimized.x.reshape((-1, 2))
    geodesic_xyz = from_angles(geodesic_angles)

    ax.plot(sake_xyz[:,0], sake_xyz[:,1], sake_xyz[:,2], color=COLORS["orange"],
            lw=2.8, marker="o", ms=3.6, mec="white", mew=.5,
            label="Segmented SAKE path (schematic)", zorder=6)
    ax.plot(geodesic_xyz[:,0], geodesic_xyz[:,1], geodesic_xyz[:,2],
            color=COLORS["green"], lw=2.8, ls="--",
            label="Surface geodesic (schematic)", zorder=7)
    p0, p1 = surface(np.vstack((start,target)))
    ax.scatter(*p0, s=48, c=COLORS["navy"], edgecolor="white", linewidth=.8,
               depthshade=False, zorder=9)
    ax.scatter(*p1, s=48, c="#b64b4b", edgecolor="white", linewidth=.8,
               depthshade=False, zorder=9)
    ax.text(p0[0]-.18, p0[1]-.20, p0[2]+.08, "initial",
            fontsize=7.7, color=COLORS["navy"])
    ax.text(p1[0]+.06, p1[1]+.08, p1[2]+.06, "target",
            fontsize=7.7, color="#8f3434")

    ax.set_xlabel(r"Control $q_1$", labelpad=1)
    ax.set_ylabel(r"Control $q_2$", labelpad=1)
    ax.set_zlabel("Embedding height\n(schematic)", labelpad=1, fontsize=8)
    ax.set_xlim(-a,a); ax.set_ylim(-b,b); ax.set_zlim(0,c*1.15)
    ax.set_box_aspect((1.45,1.15,.78))
    ax.view_init(elev=27, azim=-56)
    ax.tick_params(labelsize=7, pad=0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0,1.0,1.0,.10))
        axis.pane.set_edgecolor("#d7e0e5")
        axis._axinfo["grid"]["color"] = (.73,.78,.82,.32)
        axis._axinfo["grid"]["linewidth"] = .55
    ax.legend(loc="upper left", bbox_to_anchor=(.02,.94), ncol=2,
              frameon=True, framealpha=.9, fontsize=8)
    ax.text2D(.53,.94,"Same initial and target models; routes differ between them.",
              transform=ax.transAxes,ha="center",va="center",fontsize=8,
              color=COLORS["navy"])


def generate(out:Path):
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"ps.fonttype":42})
    fig=plt.figure(figsize=(11.5,8.0),layout="constrained")
    grid=fig.add_gridspec(2,1,height_ratios=[.85,1.25])
    top=fig.add_subplot(grid[0])
    bottom=fig.add_subplot(grid[1],projection="3d")
    panel_fit(top); panel_geometry(bottom)
    fig.suptitle("From nonlinear spectra to a refined open-system model",fontweight="bold",fontsize=13)
    out.mkdir(parents=True,exist_ok=True)
    stem="figure12_spectral_refinement_and_model_geometry"
    fig.savefig(out/f"{stem}.pdf",bbox_inches="tight")
    fig.savefig(out/f"{stem}.svg",bbox_inches="tight")
    fig.savefig(out/f"{stem}.png",dpi=360,bbox_inches="tight")
    plt.close(fig)
    (out/f"{stem}_data.json").write_text(json.dumps({
        "panel_A":"Parameter-dependent Hamiltonian and collapse operators feed a differentiable Liouvillian; automatic derivatives inserted by Duhamel expansion guide trial updates, with acceptance based on direct complex-spectrum residual.",
        "panel_B":"A schematic ellipsoid hemisphere parameterized by two controls q1 and q2; the plotted height is a schematic embedding coordinate, not a third physical control. A segmented SAKE route and a numerically energy-minimized surface geodesic connect the same initial and target models.",
        "illustrative_control_endpoints":{"initial":[-1.0,-0.45],"target":[0.75,0.55]},
        "benchmark_metric":"Pullback Euclidean metric of normalized Hamiltonian H/omega_ref and Lindblad jump operators C/sqrt(omega_ref). This is the metric used for the reported geodesic, not a claim that this benchmark uses the full state-plus-Liouvillian embedding.",
        "route_solver":"The reported geodesic is obtained by discrete path-energy minimization with fixed endpoints; the Christoffel equations provide the continuous covariant formulation.",
        "spectral_target":"Complex RP+NRP spectra at multiple waiting times."
    },indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=ROOT/"publication_artifacts/final_production_run/figures/paper_explainer")
    a=p.parse_args();generate(a.output_dir)


if __name__=="__main__":main()
