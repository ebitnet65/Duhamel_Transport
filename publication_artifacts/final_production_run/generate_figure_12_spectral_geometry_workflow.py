#!/usr/bin/env python3
"""Draw an audience-facing schematic of SAKE refinement and model geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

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
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    ax.set_title("B · A model manifold gives meaning to directions and transport",
                 loc="left",fontweight="bold",fontsize=11,pad=9)
    # Abstract two-dimensional surface.
    ax.plot([.07,.25,.43,.62,.82,.96],[.15,.13,.2,.17,.23,.19],color="#b4c1ca",lw=1.0)
    ax.plot([.10,.23,.40,.57,.74,.91],[.56,.71,.62,.77,.66,.81],color="#b4c1ca",lw=1.0)
    for k in range(5):
        x=.12+k*.17
        ax.plot([x,x+.12],[.55-.02*k,.15+.025*k],color="#d7e0e5",lw=.75)
        ax.plot([x,x+.12],[.55-.02*k,.7+.02*((k%2)*2-1)],color="#d7e0e5",lw=.75)
    # Two routes with common endpoints: optimization path and model geodesic.
    p0=(.12,.27); p1=(.90,.63)
    xs=[.12,.25,.39,.53,.69,.90]; ys=[.27,.33,.48,.43,.58,.63]
    ax.plot(xs,ys,color=COLORS["orange"],lw=2.1,marker="o",ms=3.2,label="accepted SAKE updates")
    ax.plot([p0[0],.29,.47,.66,.90],[p0[1],.40,.47,.55,p1[1]],color=COLORS["green"],lw=2,
            ls="--",label="fixed-endpoint geodesic")
    ax.scatter([p0[0],p1[0]],[p0[1],p1[1]],s=28,c=[COLORS["navy"],"#b64b4b"],zorder=5)
    # Tangent basis and its parallel-transported copy.
    ax.annotate("",xy=(.28,.44),xytext=(.18,.48),arrowprops={"arrowstyle":"-|>","color":COLORS["blue"],"lw":1.7})
    ax.annotate("",xy=(.96,.77),xytext=(.84,.81),arrowprops={"arrowstyle":"-|>","color":COLORS["purple"],"lw":1.7})
    ax.annotate("",xy=(.95,.55),xytext=(.90,.63),arrowprops={"arrowstyle":"-|>","color":COLORS["purple"],"lw":1.7})
    ax.text(.075,.19,r"$\lambda_0$",fontsize=8)
    ax.text(.895,.67,r"$\lambda^*$",fontsize=8)
    ax.text(.49,.86,r"Embed each physical model as $\Phi(\lambda)$; its local metric $G=(D\Phi)^T D\Phi$ measures model change.",
            ha="center",fontsize=8.1,color=COLORS["navy"])
    ax.legend(loc="upper center",bbox_to_anchor=(.5,.77),ncol=2,frameon=False,fontsize=7.6)
    box(ax,(.035,.015),.44,.105,
        "Pathway-frame transport: align response bases\nwhen comparing RP/NRP pathway coefficients.",
        "#edf4f8",fontsize=7.3)
    box(ax,(.525,.015),.44,.105,
        "Covariant transport: compare tangent directions;\na geodesic is a fixed-endpoint route on model space.",
        "#eef6f1",fontsize=7.3)


def generate(out:Path):
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"ps.fonttype":42})
    fig,axs=plt.subplots(2,1,figsize=(11.5,8.0),layout="constrained",gridspec_kw={"height_ratios":[.85,1.15]})
    panel_fit(axs[0]); panel_geometry(axs[1])
    fig.suptitle("From nonlinear spectra to a refined open-system model",fontweight="bold",fontsize=13)
    out.mkdir(parents=True,exist_ok=True)
    stem="figure12_spectral_refinement_and_model_geometry"
    fig.savefig(out/f"{stem}.pdf",bbox_inches="tight")
    fig.savefig(out/f"{stem}.svg",bbox_inches="tight")
    fig.savefig(out/f"{stem}.png",dpi=360,bbox_inches="tight")
    plt.close(fig)
    (out/f"{stem}_data.json").write_text(json.dumps({
        "panel_A":"Parameter-dependent Hamiltonian and collapse operators feed a differentiable Liouvillian; automatic derivatives inserted by Duhamel expansion guide trial updates, with acceptance based on direct complex-spectrum residual.",
        "panel_B":"The state-generator framework embeds model points and induces a metric; pathway-frame parallel transport and covariant tangent transport are distinct operations.",
        "benchmark_metric":"Pullback Euclidean metric of normalized Hamiltonian H/omega_ref and Lindblad jump operators C/sqrt(omega_ref). This is the metric used for the reported geodesic, not a claim that this benchmark uses the full state-plus-Liouvillian embedding.",
        "route_solver":"The reported geodesic is obtained by discrete path-energy minimization with fixed endpoints; the Christoffel equations provide the continuous covariant formulation.",
        "spectral_target":"Complex RP+NRP spectra at multiple waiting times."
    },indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=ROOT/"publication_artifacts/final_production_run/figures/paper_explainer")
    a=p.parse_args();generate(a.output_dir)


if __name__=="__main__":main()
