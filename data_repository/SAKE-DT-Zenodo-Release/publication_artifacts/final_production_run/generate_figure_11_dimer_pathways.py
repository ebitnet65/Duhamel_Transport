#!/usr/bin/env python3
"""Compile the hand-editable TikZ energy-level and DS-Feynman figure."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "publication_artifacts/final_production_run/figures/paper_explainer/figure11_dimer_energy_and_pathways.tikz"
STEM = "figure11_dimer_energy_and_pathways"


def generate(out: Path) -> None:
    if shutil.which("pdflatex") is None:
        raise RuntimeError("pdflatex is required to compile the TikZ production figure")
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out / f"{STEM}_standalone.tex"
    wrapper.write_text(
        "\\documentclass[tikz,border=3pt]{standalone}\n"
        "\\usepackage{tikz}\n"
        "\\begin{document}\n"
        f"\\input{{{SOURCE.as_posix()}}}\n"
        "\\end{document}\n"
    )
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
         "-output-directory", str(out), str(wrapper)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    (out / f"{STEM}.pdf").write_bytes((out / f"{STEM}_standalone.pdf").read_bytes())
    if shutil.which("pdftoppm"):
        subprocess.run(
            ["pdftoppm", "-png", "-r", "360", "-singlefile",
             str(out / f"{STEM}.pdf"), str(out / STEM)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
    (out / f"{STEM}_data.json").write_text(json.dumps({
        "figure": STEM,
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "editable_format": "TikZ included directly by the manuscript",
        "reference_frequency": "uncoupled site-1 exciton frequency omega_0 = 1",
        "energy_units": "E/(hbar omega_0)",
        "time_units": "tau_j = omega_0 t_j; all numerical input values unchanged",
        "states": {"g": "|00>", "e": "one-exciton eigenstates |e_->, |e_+>", "f": "|11>"},
        "pathways": ["RP* GSB", "RP* SE", "RP* ESA", "NRP* GSB", "NRP* SE", "NRP* ESA"],
        "diagram_convention": "complex-conjugate contributions: ket and bra swapped, RWA field signs reversed, time increases upward, outgoing phase-matched signal points left after pulse 3",
        "energy_labels": {
            "one_exciton": "omega_pm = (omega_1+omega_2)/2 +/- sqrt(((omega_2-omega_1)/2)^2 + J_12^2)",
            "biexciton": "omega_1 + omega_2 + U",
            "equal_site_limit": "omega_0 +/- J_12 and 2 omega_0 + U",
        },
        "model_parameters": {"omega_1_over_omega_0": 1.0, "omega_2_over_omega_0": 1.18,
                             "J_12_over_omega_0": 0.035, "U_over_omega_0": -0.06},
    }, indent=2) + "\n")
    wrapper.unlink(missing_ok=True)
    for suffix in (".aux", ".log", ".out"):
        (out / f"{STEM}_standalone{suffix}").unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "publication_artifacts/final_production_run/figures/paper_explainer")
    args = parser.parse_args()
    generate(args.output_dir)


if __name__ == "__main__":
    main()
