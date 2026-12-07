#!/usr/bin/env python3
"""Draw the four-level dimer energy scheme and its six RP/NRP DS-Feynman paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

PARAMETERS = {"omega_1_eV": 1.0, "omega_2_eV": 1.18,
              "J_12_eV": 0.035, "biexciton_anharmonicity_eV": -0.06}
PATHS = [
    {"sector":"RP", "kind":"GSB", "label":"L-L+R+", "sides":"LLR", "fields":"-++",
     "states":[("g","g"),("e","g"),("g","g"),("g","e")]},
    {"sector":"RP", "kind":"SE", "label":"L-R+L+", "sides":"LRL", "fields":"-++",
     "states":[("g","g"),("e","g"),("e","e"),("g","e")]},
    {"sector":"RP", "kind":"ESA", "label":"L-R+R+", "sides":"LRR", "fields":"-++",
     "states":[("g","g"),("e","g"),("e","e"),("e","f")]},
    {"sector":"NRP", "kind":"SE", "label":"R+L-L+", "sides":"RLL", "fields":"+-+",
     "states":[("g","g"),("g","e"),("e","e"),("g","e")]},
    {"sector":"NRP", "kind":"ESA", "label":"R+L-R+", "sides":"RLR", "fields":"+-+",
     "states":[("g","g"),("g","e"),("e","e"),("e","f")]},
    {"sector":"NRP", "kind":"GSB", "label":"R+R-R+", "sides":"RRR", "fields":"+-+",
     "states":[("g","g"),("g","e"),("g","g"),("g","e")]},
]
STATE_COLORS = {"g":"#343a40", "e":"#1f77b4", "f":"#8e5ea2"}
PULSE_COLORS = {"+":"#d97706", "-":"#147d64"}


def save(fig, output: Path, stem: str):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output/f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output/f"{stem}.svg", bbox_inches="tight")
    fig.savefig(output/f"{stem}.png", dpi=360, bbox_inches="tight")
    plt.close(fig)


def draw_energy(ax):
    w1, w2, coupling = (PARAMETERS[k] for k in ("omega_1_eV", "omega_2_eV", "J_12_eV"))
    anh = PARAMETERS["biexciton_anharmonicity_eV"]
    mean, halfdiff = 0.5*(w1+w2), 0.5*(w2-w1)
    splitting = np.sqrt(halfdiff**2 + coupling**2)
    eminus, eplus = mean-splitting, mean+splitting
    ef = w1+w2+anh
    x = {"g":0.8, "m":3.1, "p":5.4, "f":8.0}
    levels = [(x["g"],0.0,r"$|00\rangle$, $E=0$"),
              (x["m"],eminus,rf"$|e_-\rangle$, {eminus:.3f} eV"),
              (x["p"],eplus,rf"$|e_+\rangle$, {eplus:.3f} eV"),
              (x["f"],ef,rf"$|11\rangle$, {ef:.2f} eV")]
    for xx, energy, _label in levels:
        ax.plot([xx-.55,xx+.55],[energy,energy],color="#243746",lw=2.4,solid_capstyle="round")
    # Optical absorption and ESA transitions. Site dipole labels become mixed
    # exciton transition moments after diagonalizing the one-excitation block.
    arrows=[(x["g"],0.03,x["m"],eminus-.03,"$\\mu_{g-}$","#d97706",-.18),
            (x["g"],0.03,x["p"],eplus-.03,"$\\mu_{g+}$","#d97706",.18),
            (x["m"],eminus+.03,x["f"],ef-.03,"$\\mu_{-f}$","#8e5ea2",-.2),
            (x["p"],eplus+.03,x["f"],ef-.03,"$\\mu_{+f}$","#8e5ea2",.2)]
    for x0,y0,x1,y1,label,color,offset in arrows:
        start=(x0+offset,y0); end=(x1+offset,y1)
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=12,
                                    lw=1.4,color=color,shrinkA=3,shrinkB=4))
        xm,ym=0.5*(start[0]+end[0]),0.5*(start[1]+end[1])
        ax.text(xm+0.1,ym,label,color=color,fontsize=9,ha="center",va="center")
    for xx, energy, label in levels:
        ax.text(xx,energy+0.07,label,ha="center",va="bottom",fontsize=9)
    ax.set_xlim(-.2,9.05); ax.set_ylim(-.15,2.42)
    ax.set_ylabel("Energy (eV)")
    ax.set_xticks([]); ax.spines[["top","right","bottom"]].set_visible(False)
    ax.set_title("A · Four-level dimer and optically allowed transitions",loc="left",fontweight="bold")
    ax.text(8.95,.045,r"$J_{12}=0.035$ eV; $\Delta_B=-0.06$ eV",
            ha="right",va="bottom",fontsize=8.0,color="#555")
    return {"E_minus_eV":float(eminus),"E_plus_eV":float(eplus),"E_f_eV":float(ef)}


def draw_path(ax, item):
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    ax.set_title(f"{item['sector']} · {item['kind']} · {item['label']}",
                 loc="left",fontsize=9,fontweight="bold",pad=2)
    ax.text(.29,.94,"ket",ha="center",va="center",fontsize=7.5,color="#343a40")
    ax.text(.71,.94,"bra",ha="center",va="center",fontsize=7.5,color="#343a40")
    ax.plot([.29,.29],[.14,.89],color=".72",lw=.8)
    ax.plot([.71,.71],[.14,.89],color=".72",lw=.8)
    state_y=[.88,.66,.43,.20]
    pulse_y=[.77,.54,.31]
    # State on each side after each interaction interval.
    for (ket,bra), yy in zip(item["states"],state_y,strict=True):
        ax.text(.25,yy,ket,ha="right",va="center",fontsize=8.5,
                color=STATE_COLORS[ket],fontweight="bold")
        ax.text(.75,yy,bra,ha="left",va="center",fontsize=8.5,
                color=STATE_COLORS[bra],fontweight="bold")
    for idx,(side,field,yy) in enumerate(zip(item["sides"],item["fields"],pulse_y,strict=True),1):
        color=PULSE_COLORS[field]
        if side=="L":
            ax.add_patch(FancyArrowPatch((.045,yy),(.285,yy),arrowstyle="-|>",mutation_scale=8,lw=1.2,color=color))
            ax.text(.04,yy+.038,rf"$E_{idx}^{{{field}}}$",ha="left",va="bottom",fontsize=7,color=color)
        else:
            ax.add_patch(FancyArrowPatch((.955,yy),(.715,yy),arrowstyle="-|>",mutation_scale=8,lw=1.2,color=color))
            ax.text(.96,yy+.038,rf"$E_{idx}^{{{field}}}$",ha="right",va="bottom",fontsize=7,color=color)
    for label,yy in zip((r"$t_1$",r"$t_2$",r"$t_3$"),(.665,.435,.205),strict=True):
        ax.text(.5,yy,label,ha="center",va="center",fontsize=7,color="#576574",
                bbox={"facecolor":"white","edgecolor":"none","pad":.4})


def generate(out: Path):
    plt.rcParams.update({"font.size":9,"axes.labelsize":9,"axes.titlesize":10,
                         "pdf.fonttype":42,"ps.fonttype":42})
    fig=plt.figure(figsize=(12.5,9.0),layout="constrained")
    gs=fig.add_gridspec(3,3,height_ratios=[1.05,1,1])
    energy_ax=fig.add_subplot(gs[0,:])
    energies=draw_energy(energy_ax)
    for n,item in enumerate(PATHS):
        draw_path(fig.add_subplot(gs[1+n//3,n%3]),item)
    fig.suptitle("Four-level exciton dimer: energy scheme and phase-matched pathways",fontweight="bold")
    fig.text(.5,.003,
             r"$g=|00\rangle$, $e=|e_\pm\rangle$, $f=|11\rangle$; arrows show pulse interactions on the ket (L) or bra (R). "
             "GSB, SE, and ESA differ in the density-matrix states during $t_2$ and after pulse 3.",
             ha="center",fontsize=8)
    stem="figure11_dimer_energy_and_pathways"
    save(fig,out,stem)
    out.mkdir(parents=True,exist_ok=True)
    (out/f"{stem}_data.json").write_text(json.dumps({
        "fixed_parameters":PARAMETERS,"derived_energies":energies,
        "pathways":[{k:v for k,v in item.items()} for item in PATHS],
        "state_key":{"g":"electronic ground state |00>","e":"one-exciton eigenstate |e+> or |e->",
                     "f":"biexciton state |11>"},
        "convention":"Pulse side is the ket (L) or bra (R); field signs are the rotating-wave components used by canonical_pathways."
    },indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=ROOT/"publication_artifacts/final_production_run/figures/paper_explainer")
    a=p.parse_args(); generate(a.output_dir)


if __name__=="__main__": main()
