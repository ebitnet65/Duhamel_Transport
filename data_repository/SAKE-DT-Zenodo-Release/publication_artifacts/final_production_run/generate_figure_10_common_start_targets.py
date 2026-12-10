#!/usr/bin/env python3
"""Generate an experimentalist-facing start/target atlas and geodesic movie.

The static 2x2 figure shows the real (absorptive) component of the combined
RP+NRP response: the common reference model at t2=1 ps, followed by synthetic
experimental target spectra at each of the three waiting times. The movie shows
both real and imaginary components along the saved endpoint-fixed geodesic.
All spectra are reevaluated on a configurable frequency grid from the archived
model manifest and saved inverse/geodesic parameter paths.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, PillowWriter, writers

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Liouville_transport_general as general
from exciton_dimer_model import exciton_dimer_model
from fit_v_system_transport_signal import pathway_signal_grid


def _parameter_map(config: dict) -> general.ParameterMap:
    reference = dict(config["reference_parameters"])
    reference["temperature"] = 1.0 / reference.pop("beta_12")
    names, scales = config["parameter_order"], config["control_scales"]
    controls = tuple(general.ControlSpec(name=name, reference_value=reference[name], scale=scale)
                     for name, scale in zip(names, scales, strict=True))
    return general.ParameterMap(reference_params=reference, controls=controls)


def _direct(model, pmap, lam, omega, times, eta, pathways):
    controls = np.asarray(lam, dtype=float)
    if controls.ndim == 1:
        controls = controls[None, :]
        single = True
    elif controls.ndim == 2:
        single = False
    else:
        raise ValueError("Control point must be one vector or a two-dimensional path")
    path_spectra = []
    for control in controls:
        spectra = []
        for t2 in times:
            pathways_at_time = pathway_signal_grid(
                model, pmap, control, omega, omega, pathways, tau2=float(t2), eta=float(eta)
            )
            spectra.append(np.sum(pathways_at_time, axis=1).reshape(len(omega), len(omega)))
        path_spectra.append(np.asarray(spectra))
    result = np.asarray(path_spectra)
    return result[0] if single else result


def _save_figure(fig, out: Path, stem: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(out / f"{stem}.png", dpi=360, bbox_inches="tight")
    plt.close(fig)


def _make_static(omega, start, targets, times, reference_time, out, stem):
    arrays = [start.real, *[x.real for x in targets]]
    limit = max(float(np.max(np.abs(a))) for a in arrays)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("The plotted spectra must have a finite, positive scale")
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.0), layout="constrained")
    panels = [(start.real, f"A · Common starting model · $\\tau_2={reference_time:g}$")]
    panels.extend((target.real, f"{chr(ord('B')+i)} · Synthetic target · $\\tau_2={t:g}$")
                  for i, (target, t) in enumerate(zip(targets, times, strict=True)))
    artist = None
    for ax, (spectrum, title) in zip(axes.flat, panels, strict=True):
        artist = ax.contourf(omega, omega, spectrum.T, levels=np.linspace(-limit, limit, 25),
                             cmap="RdBu_r", extend="both")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(r"Excitation frequency, $\omega_1/\omega_0$")
        ax.set_ylabel(r"Emission frequency, $\omega_3/\omega_0$")
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(direction="out", length=3)
    cb = fig.colorbar(artist, ax=axes, shrink=0.88, pad=0.025)
    cb.set_label(r"Absorptive signal, $\mathrm{Re}(S_{RP}+S_{NRP})$ (a.u.)")
    fig.suptitle("Synthetic 2D spectra: reference model and target data", fontweight="bold")
    _save_figure(fig, out, stem)
    return limit


def _make_movie(omega, spectra, route, names, scales, reference, times, movie_time,
                output_file, fps, color_limit, omega0, mp4_file=None):
    times = np.asarray(times, dtype=float)
    ti = int(np.argmin(np.abs(times - movie_time)))
    if not np.isclose(times[ti], movie_time):
        raise ValueError(f"Movie scaled time {movie_time:g} not in waiting-time grid {times.tolist()}")
    frames = spectra[:, ti]
    route_values = reference[None, :] + route * scales[None, :]
    labels = [r"$J_{12}/E_0$", r"$k_{12}/\omega_0$",
              r"$\gamma_{\phi,1}/\omega_0$", r"$\gamma_{\phi,2}/\omega_0$"]
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.1), layout="constrained")
    artists = []
    for ax, component, title in zip(axes, ("real", "imag"), ("Absorptive component", "Dispersive component"), strict=True):
        arr = frames[0].real if component == "real" else frames[0].imag
        art = ax.contourf(omega, omega, arr.T, levels=np.linspace(-color_limit, color_limit, 25),
                          cmap="RdBu_r", extend="both")
        artists.append(art)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(r"Excitation frequency, $\omega_1/\omega_0$")
        ax.set_ylabel(r"Emission frequency, $\omega_3/\omega_0$")
        ax.set_aspect("equal", adjustable="box")
    fig.colorbar(artists[0], ax=axes, shrink=.86, label="Signal (a.u.)")
    writer = PillowWriter(fps=fps, metadata={"loop": 0})
    writer.setup(fig, str(output_file), dpi=100)
    video_writer = None
    if mp4_file is not None and writers.is_available("ffmpeg"):
        video_writer = FFMpegWriter(fps=fps, codec="libx264",
                                     extra_args=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                                                 "-pix_fmt", "yuv420p"])
        video_writer.setup(fig, str(mp4_file), dpi=100)
    for index, (spectrum, q, p) in enumerate(zip(frames, route, route_values, strict=True)):
        for ax, component in zip(axes, ("real", "imag"), strict=True):
            for coll in list(ax.collections):
                coll.remove()
            arr = spectrum.real if component == "real" else spectrum.imag
            ax.contourf(omega, omega, arr.T, levels=np.linspace(-color_limit, color_limit, 25),
                        cmap="RdBu_r", extend="both")
        frac = index / max(len(frames)-1, 1)
        ptext = "   ".join(f"{lab}={val/omega0:.4g}" for lab, val in zip(labels, p, strict=True))
        fig.suptitle(f"Direct spectra on physical-metric geodesic · $\\tau_2={times[ti]:g}$ · {frac:.0%} route progress\n{ptext}",
                     fontweight="bold", fontsize=10)
        fig.canvas.draw()
        writer.grab_frame()
        if video_writer is not None:
            video_writer.grab_frame()
    writer.finish()
    if video_writer is not None:
        video_writer.finish()
    plt.close(fig)


def generate(args):
    config = json.loads(args.manifest.read_text())
    inverse_meta = json.loads((args.inverse_dir / "inverse_recovery.json").read_text())
    geodesic_meta = json.loads((args.geodesic_dir / "geodesic_inverse_recovery.json").read_text())
    with np.load(args.inverse_dir / "inverse_recovery_arrays.npz") as z:
        old = {k: z[k] for k in z.files}
    with np.load(args.geodesic_dir / "geodesic_inverse_recovery_arrays.npz") as z:
        geo = {k: z[k] for k in z.files}
    times = np.asarray(old["waiting_times"], float)
    omega = np.linspace(config["spectroscopy"]["omega_min"], config["spectroscopy"]["omega_max"], args.n_omega)
    omega0 = float(config["reference_parameters"]["omega_1"])
    omega_scaled = omega / omega0
    reference_time = args.reference_waiting_time
    if not np.any(np.isclose(times, reference_time)):
        raise ValueError(f"Reference scaled waiting time {reference_time:g} not in saved grid {times.tolist()}")
    model = exciton_dimer_model()
    pmap = _parameter_map(config)
    pathways = general.canonical_pathways(config["spectroscopy"]["sectors"])
    eta = float(config["spectroscopy"]["eta"])
    q0 = np.asarray(geo["geodesic_lambda"][0], float)
    qtruth = np.asarray(old["truth_lambda"], float)
    start_by_time = _direct(model, pmap, q0, omega, [reference_time], eta, pathways)[0]
    exact_truth = _direct(model, pmap, qtruth, omega, times, eta, pathways)
    rms = float(np.sqrt(np.mean(np.abs(exact_truth)**2)))
    noise_std = args.noise_fraction * rms
    rng = np.random.default_rng(args.seed)
    observed = exact_truth + noise_std * (rng.standard_normal(exact_truth.shape)
                                          + 1j * rng.standard_normal(exact_truth.shape))
    geodesic_spectra = _direct(model, pmap, geo["geodesic_lambda"], omega,
                               [args.movie_waiting_time], eta, pathways)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    stem = "figure10_common_start_and_targets"
    limit = _make_static(omega_scaled, start_by_time, observed, times, reference_time, out, stem)
    names = config["parameter_order"]
    reference = np.asarray([config["reference_parameters"][n] for n in names], float)
    scales = np.asarray(config["control_scales"], float)
    movie_path = out / "movie1_geodesic_spectral_evolution.gif"
    requested_mp4 = out / "movie1_geodesic_spectral_evolution.mp4"
    movie_limit = max(float(np.max(np.abs(geodesic_spectra[:, :, :, :].real))),
                      float(np.max(np.abs(geodesic_spectra[:, :, :, :].imag))))
    _make_movie(omega_scaled, geodesic_spectra, geo["geodesic_lambda"], names, scales,
                reference, [args.movie_waiting_time], args.movie_waiting_time, movie_path,
                args.fps, movie_limit, omega0,
                mp4_file=requested_mp4)
    movie_mp4 = requested_mp4 if requested_mp4.exists() and requested_mp4.stat().st_size else None
    arrays_file = out / "figure10_common_start_and_targets_data.npz"
    np.savez_compressed(arrays_file, omega=omega, omega_scaled=omega_scaled,
                        omega0_reference=omega0, waiting_times=times, tau2=times,
                        common_start_spectrum=start_by_time, exact_truth_spectra=exact_truth,
                        observed_target_spectra=observed, geodesic_lambda=geo["geodesic_lambda"],
                        movie_waiting_time=np.asarray([args.movie_waiting_time]),
                        geodesic_movie_spectra=geodesic_spectra)
    metadata = {
        "figure": stem, "movie": movie_path.name,
        "movie_mp4": movie_mp4.name if movie_mp4 else None,
        "truth_case": inverse_meta["truth_case"], "spectroscopy": "combined complex RP+NRP",
        "static_component": "real absorptive component; synthetic Gaussian noise added to B-D",
        "common_start_tau2": reference_time,
        "target_tau2_values": times.tolist(), "movie_tau2": args.movie_waiting_time,
        "movie_spectrum_source": "direct model response reevaluated at each saved geodesic vertex; no interpolation or parallel-transport reconstruction",
        "frequency_grid_points": args.n_omega,
        "frequency_range_raw_eV": [float(omega[0]), float(omega[-1])], "eta_raw_eV": eta,
        "frequency_range_scaled": [float(omega_scaled[0]), float(omega_scaled[-1])],
        "eta_scaled": eta / omega0,
        "scaled_frequency_reference_omega0_eV": omega0,
        "figure_frequency_labels": "omega_1/omega_0 and omega_3/omega_0",
        "figure_waiting_time_label": "tau_2 = omega_0 t_2 (dimensionless; numerical grid unchanged)",
        "figure_parameter_labels": "J_12/E_0, k_12/omega_0, gamma_phi,1/omega_0, gamma_phi,2/omega_0",
        "noise_fraction_of_target_rms": args.noise_fraction, "noise_seed": args.seed,
        "noise_std_per_real_or_imag_component": noise_std,
        "geodesic_vertices": len(geo["geodesic_lambda"]),
        "geodesic_metric": geodesic_meta["metric"],
        "spectral_color_limits": {"static_absorptive": [-limit, limit],
                                   "movie_real_imag": [-movie_limit, movie_limit]},
        "input_inverse_metadata": str(args.inverse_dir / "inverse_recovery.json"),
        "input_geodesic_metadata": str(args.geodesic_dir / "geodesic_inverse_recovery.json"),
    }
    (out / "figure10_common_start_and_targets_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "publication_artifacts/final_production_run/test_cases.json")
    parser.add_argument("--inverse-dir", type=Path, default=ROOT / "publication_artifacts/final_production_run/results/inverse_recovery_n17")
    parser.add_argument("--geodesic-dir", type=Path, default=ROOT / "publication_artifacts/final_production_run/results/geodesic_inverse_recovery_n17")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "publication_artifacts/final_production_run/figures/geodesic_spectral_evolution")
    parser.add_argument("--n-omega", type=int, default=101)
    parser.add_argument("--reference-waiting-time", type=float, default=1.0)
    parser.add_argument("--movie-waiting-time", type=float, default=1.0)
    parser.add_argument("--noise-fraction", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--fps", type=int, default=2)
    args = parser.parse_args()
    if args.n_omega < 3 or args.fps < 1 or args.noise_fraction < 0:
        parser.error("n-omega must be >=3, fps >=1, and noise-fraction nonnegative")
    generate(args)


if __name__ == "__main__":
    main()
