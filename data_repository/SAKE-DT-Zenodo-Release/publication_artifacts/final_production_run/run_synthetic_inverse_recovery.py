#!/usr/bin/env python3
"""Recover four dimer parameters from a synthetic complex 2D spectrum.

The optimizer proposes updates with a recentered third-order SAKE chart and
accepts/rejects them using direct target-model spectra. Parallel transport is
then evaluated along that same accepted path. Both methods' accumulated maps
are converted to the raw pathway coordinates of the common initial model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import Bounds, minimize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Liouville_autodiff as autodiff
import Liouville_pathway_parallel_transport as pathway_pt
import Liouville_transport_general as general
from exciton_dimer_autodiff import jax_exciton_dimer_liouvillian
from exciton_dimer_model import exciton_dimer_model
from fit_v_system_transport_signal import (
    duhamel_transport_expansion_2d,
    pathway_signal_grid,
    pathway_state_grid_matrix,
    project_transport_derivative,
    transported_signal,
)


def _parameter_map(config: dict, center: np.ndarray) -> general.ParameterMap:
    reference = dict(config["reference_parameters"])
    reference["temperature"] = 1.0 / reference.pop("beta_12")
    names = config["parameter_order"]
    scales = config["control_scales"]
    for name, scale, value in zip(names, scales, center, strict=True):
        reference[name] += float(scale) * float(value)
    controls = tuple(general.ControlSpec(name=name, reference_value=reference[name], scale=scale)
                     for name, scale in zip(names, scales, strict=True))
    return general.ParameterMap(reference_params=reference, controls=controls)


def _direct_spectra(model, pmap, lam, omega, times, eta, all_paths):
    out = {}
    for ti, t2 in enumerate(times):
        signals = pathway_signal_grid(model, pmap, lam, omega, omega, all_paths,
                                      tau2=float(t2), eta=eta)
        out[ti] = np.sum(signals, axis=1).reshape(len(omega), len(omega))
    return out


def _loss(predicted: dict[int, np.ndarray], observed: dict[int, np.ndarray]) -> float:
    numerator = sum(float(np.linalg.norm(predicted[i] - observed[i])**2) for i in observed)
    denominator = sum(float(np.linalg.norm(observed[i])**2) for i in observed)
    return numerator / max(denominator, 1e-28)


def _hermitian_polar_factor(frame: np.ndarray) -> np.ndarray:
    _u, singular, vh = np.linalg.svd(frame, full_matrices=False)
    return vh.conj().T @ np.diag(singular) @ vh


def run(args: argparse.Namespace) -> dict:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    config = manifest
    spec = config["spectroscopy"]
    names = config["parameter_order"]
    scales = np.asarray(config["control_scales"], dtype=float)
    times = np.asarray(args.waiting_times or spec["waiting_times"], dtype=float)
    omega = np.linspace(spec["omega_min"], spec["omega_max"], args.n_omega)
    model = exciton_dimer_model()
    base_map = _parameter_map(config, np.zeros(len(names)))
    all_paths = general.canonical_pathways(spec["sectors"])
    case = next((row for row in config["test_cases"] if row["id"] == args.truth_case), None)
    if case is None:
        raise ValueError(f"Unknown truth case {args.truth_case!r}")
    truth_lam = np.asarray(case["scaled_displacement"], dtype=float)
    start_lam = np.asarray(args.initial_lambda, dtype=float)
    if start_lam.shape != truth_lam.shape:
        raise ValueError("initial lambda must have one value per fitted control")

    exact_truth = _direct_spectra(model, base_map, truth_lam, omega, times,
                                  float(spec["eta"]), all_paths)
    rng = np.random.default_rng(args.seed)
    rms = float(np.sqrt(np.mean(np.concatenate([x.ravel() for x in exact_truth.values()])
                                .__abs__()**2)))
    # The noise fraction sets the standard deviation of each real or imaginary
    # component. The RMS magnitude of the complex perturbation is sqrt(2) times this.
    noise_std = args.noise_fraction * rms
    observed = {
        ti: value + noise_std * (rng.standard_normal(value.shape)
                                 + 1j * rng.standard_normal(value.shape))
        for ti, value in exact_truth.items()
    }

    print("Preparing autodiff Liouvillian derivatives...", flush=True)
    derivative_start = time.perf_counter()
    derivative_template = autodiff.jax_liouvillian_derivatives(
        jax_exciton_dimer_liouvillian, base_map,
        liouville_dimension=16, max_order=3,
    )
    derivative_seconds = time.perf_counter() - derivative_start
    selected_by_time: dict[int, dict[str, list]] = {}

    def make_chart(center: np.ndarray):
        pmap = _parameter_map(config, center)
        derivatives = {key: np.array(value, copy=True)
                       for key, value in derivative_template.items()}
        derivatives[()] = model.L(pmap.params(pmap.zero()))
        chart = {}
        for ti, t2 in enumerate(times):
            sector_rows = {}
            for sector in spec["sectors"]:
                if ti not in selected_by_time:
                    selected_by_time[ti] = {}
                if sector not in selected_by_time[ti]:
                    candidates = general.canonical_pathways((sector,))
                    state_matrix = pathway_state_grid_matrix(
                        model, pmap, pmap.zero(), omega, omega, candidates,
                        tau2=float(t2), eta=float(spec["eta"]),
                    )
                    indices, _labels, _residuals = general.select_independent_columns(
                        state_matrix, [item.label for item in candidates],
                        rtol=float(config["transport"]["pathway_basis_rtol"]),
                    )
                    selected_by_time[ti][sector] = [candidates[i] for i in indices]
                pathways = selected_by_time[ti][sector]
                reference_signal = pathway_signal_grid(
                    model, pmap, pmap.zero(), omega, omega, pathways,
                    tau2=float(t2), eta=float(spec["eta"]),
                )
                reference_state = pathway_state_grid_matrix(
                    model, pmap, pmap.zero(), omega, omega, pathways,
                    tau2=float(t2), eta=float(spec["eta"]),
                )
                expansion = duhamel_transport_expansion_2d(
                    model, pmap, omega, omega, pathways,
                    liouvillian_derivatives=derivatives, tau2=float(t2),
                    eta=float(spec["eta"]),
                    n_quad=int(config["transport"]["duhamel_n_quad"]),
                    max_order=3,
                    rcond=float(config["transport"]["projection_rcond"]),
                )
                sector_rows[sector] = {
                    "pathways": pathways,
                    "reference_signal": reference_signal,
                    "reference_state": reference_state,
                    "expansion": expansion,
                }
            chart[ti] = sector_rows
        return pmap, chart

    center = start_lam.copy()
    pmap, chart = make_chart(center)
    current_direct = _direct_spectra(model, base_map, center, omega, times,
                                     float(spec["eta"]), all_paths)
    current_loss = _loss(current_direct, observed)
    accepted_points = [center.copy()]
    accepted_step_maps: list[dict[int, dict[str, np.ndarray]]] = []
    accepted_sake_local_predictions = [current_direct]
    attempts = []
    radius = float(args.initial_radius)
    physical_lower = np.asarray(args.lower_bounds, dtype=float)
    physical_upper = np.asarray(args.upper_bounds, dtype=float)
    if physical_lower.shape != scales.shape or physical_upper.shape != scales.shape:
        raise ValueError("bounds must have one physical value per fitted control")
    iteration_start = time.perf_counter()
    baseline_values = np.asarray([config["reference_parameters"][name] for name in names], dtype=float)

    for iteration in range(args.max_iterations):
        remaining = truth_lam - center
        if np.linalg.norm(remaining) <= args.parameter_tolerance:
            break

        def predict_sake(displacement):
            result = {}
            for ti in range(len(times)):
                sectors = [
                    transported_signal(row["reference_signal"], row["expansion"],
                                       displacement, order=3).reshape(len(omega), len(omega))
                    for row in chart[ti].values()
                ]
                result[ti] = sum(sectors)
            return result

        objective = lambda displacement: _loss(predict_sake(displacement), observed)
        bounds = Bounds((physical_lower-baseline_values) / scales - center,
                        (physical_upper-baseline_values) / scales - center)
        x0 = remaining.copy()
        norm = np.linalg.norm(x0)
        if norm > 0.8 * radius:
            x0 *= 0.8 * radius / norm
        result = minimize(
            objective, x0, method="SLSQP", bounds=bounds,
            constraints=({"type": "ineq", "fun": lambda x: radius**2-float(x@x)},),
            options={"ftol": args.optimizer_tolerance, "maxiter": 160},
        )
        step = np.asarray(result.x, dtype=float)
        step_norm = float(np.linalg.norm(step))
        if step_norm > radius:
            step *= radius / step_norm
            step_norm = radius
        proposal = center + step
        sake_trial = predict_sake(step)
        direct_trial = _direct_spectra(model, base_map, proposal, omega, times,
                                       float(spec["eta"]), all_paths)
        sake_current_loss = objective(np.zeros_like(center))
        sake_trial_loss = _loss(sake_trial, observed)
        predicted_reduction = sake_current_loss - sake_trial_loss
        actual_reduction = current_loss - _loss(direct_trial, observed)
        rho = actual_reduction / max(predicted_reduction, 1e-16)
        accepted = bool(actual_reduction > 0 and rho >= args.acceptance_threshold)
        row = {
            "attempt": iteration,
            "accepted": accepted,
            "optimizer_success": bool(result.success),
            "optimizer_message": str(result.message),
            "center_lambda": center.tolist(),
            "proposal_lambda": proposal.tolist(),
            "radius": radius,
            "step_norm": step_norm,
            "current_direct_relative_loss": current_loss,
            "sake_predicted_relative_loss": sake_trial_loss,
            "direct_proposal_relative_loss": _loss(direct_trial, observed),
            "trust_ratio": float(rho),
            "optimizer_evaluations": int(result.nfev),
        }
        attempts.append(row)
        print(f"step {iteration+1}: accepted={accepted}, direct loss="
              f"{row['direct_proposal_relative_loss']:.4g}, rho={rho:.3g}, radius={radius:.3g}",
              flush=True)
        if accepted:
            step_maps = {}
            for ti, sectors in chart.items():
                step_maps[ti] = {
                    sector: row_data["expansion"].evaluate(step, order=3).T
                    for sector, row_data in sectors.items()
                }
            accepted_step_maps.append(step_maps)
            accepted_points.append(proposal.copy())
            accepted_sake_local_predictions.append(sake_trial)
            center = proposal
            current_direct = direct_trial
            current_loss = _loss(current_direct, observed)
            if rho > 0.75 and step_norm > 0.8*radius:
                radius = min(1.5*radius, args.maximum_radius)
            elif rho < 0.25:
                radius = max(0.5*radius, args.minimum_radius)
            if iteration + 1 < args.max_iterations:
                pmap, chart = make_chart(center)
        else:
            radius *= 0.5
            if radius < args.minimum_radius:
                break

    elapsed = time.perf_counter() - iteration_start
    accepted_path = np.asarray(accepted_points)
    n_path = len(accepted_points)
    n_time = len(times)
    n_sector = len(spec["sectors"])
    if n_path == 1:
        raise RuntimeError("No inverse-recovery step was accepted; adjust target, noise, or trust-region settings.")
    channel_count = len(next(iter(selected_by_time[0].values())))
    sake_global_maps = np.empty((n_path, n_time, n_sector, channel_count, channel_count), dtype=complex)
    pt_global_maps = np.empty_like(sake_global_maps)
    exact_global_maps = np.empty_like(sake_global_maps)
    pt_step_maps = np.zeros_like(sake_global_maps)
    sake_common_spectra = np.zeros((n_path, n_time, len(omega), len(omega)), complex)
    pt_common_spectra = np.zeros_like(sake_common_spectra)
    pt_local_spectra = np.zeros_like(sake_common_spectra)
    exact_common_spectra = np.zeros_like(sake_common_spectra)
    direct_path_spectra = []
    pt_diagnostics = {}

    for ti, t2 in enumerate(times):
        for si, sector in enumerate(spec["sectors"]):
            pathways = selected_by_time[ti][sector]
            frame_stack = np.asarray([
                pathway_state_grid_matrix(model, base_map, point, omega, omega, pathways,
                                          tau2=float(t2), eta=float(spec["eta"]))
                for point in accepted_path
            ])
            pt_result = pathway_pt.parallel_transport_pathway_frames(
                accepted_path, frames=frame_stack,
                rcond=float(config["transport"]["pathway_basis_rtol"]),
            )
            initial_factor = _hermitian_polar_factor(frame_stack[0])
            reference_signal = pathway_signal_grid(
                model, base_map, accepted_path[0], omega, omega, pathways,
                tau2=float(t2), eta=float(spec["eta"]),
            )
            pt_local_spectra[0, ti] += (reference_signal @ np.ones(channel_count, complex)).reshape(
                len(omega), len(omega)
            )
            cumulative_sake = np.eye(channel_count, dtype=complex)
            pt_step_maps[0, ti, si] = np.eye(channel_count, dtype=complex)
            for pi in range(n_path):
                if pi > 0:
                    cumulative_sake = cumulative_sake @ accepted_step_maps[pi-1][ti][sector]
                endpoint_factor = _hermitian_polar_factor(frame_stack[pi])
                pt_map = np.linalg.solve(
                    initial_factor,
                    pt_result.cumulative_transport_maps[pi].conj().T @ endpoint_factor,
                )
                if pi > 0:
                    previous_factor = _hermitian_polar_factor(frame_stack[pi-1])
                    local_pt_map = np.linalg.solve(
                        previous_factor,
                        pt_result.local_transport_maps[pi-1].conj().T @ endpoint_factor,
                    )
                    pt_step_maps[pi, ti, si] = local_pt_map
                    previous_signal = pathway_signal_grid(
                        model, base_map, accepted_path[pi-1], omega, omega, pathways,
                        tau2=float(t2), eta=float(spec["eta"]),
                    )
                    pt_local_spectra[pi, ti] += (
                        previous_signal @ (local_pt_map @ np.ones(channel_count, complex))
                    ).reshape(len(omega), len(omega))
                exact_map = project_transport_derivative(
                    frame_stack[0], frame_stack[pi],
                    rcond=float(config["transport"]["projection_rcond"]),
                )[0].T
                sake_global_maps[pi, ti, si] = cumulative_sake
                pt_global_maps[pi, ti, si] = pt_map
                exact_global_maps[pi, ti, si] = exact_map
                ones = np.ones(channel_count, dtype=complex)
                sake_common_spectra[pi, ti] += (reference_signal @ (cumulative_sake @ ones)).reshape(len(omega), len(omega))
                pt_common_spectra[pi, ti] += (reference_signal @ (pt_map @ ones)).reshape(len(omega), len(omega))
                exact_common_spectra[pi, ti] += (reference_signal @ (exact_map @ ones)).reshape(len(omega), len(omega))
            pt_diagnostics[f"t{ti}_{sector}"] = {
                "max_principal_angle_rad": float(np.max(pt_result.principal_angles, initial=0.0)),
                "max_frame_condition": float(np.max(pt_result.frame_condition_numbers)),
                "max_raw_state_projection_error": float(np.max([
                    np.linalg.norm(frame_stack[0] @ exact_global_maps[pi, ti, si]-frame_stack[pi])
                    / max(np.linalg.norm(frame_stack[pi]), 1e-14) for pi in range(n_path)
                ])),
            }
    for point in accepted_path:
        direct_path_spectra.append(_direct_spectra(
            model, base_map, point, omega, times, float(spec["eta"]), all_paths
        ))

    direct_stack = np.asarray([[item[ti] for ti in range(n_time)] for item in direct_path_spectra])
    sake_common_stack = sake_common_spectra
    pt_common_stack = pt_common_spectra
    exact_common_stack = exact_common_spectra
    local_sake_stack = np.asarray([
        np.asarray([accepted_sake_local_predictions[pi][ti] for ti in range(n_time)])
        for pi in range(n_path)
    ])
    observed_stack = np.asarray([observed[ti] for ti in range(n_time)])
    truth_stack = np.asarray([exact_truth[ti] for ti in range(n_time)])
    relative_error = lambda values: np.asarray([
        np.linalg.norm(value-observed_stack, axis=(-2, -1))
        / np.maximum(np.linalg.norm(observed_stack, axis=(-2, -1)), 1e-14)
        for value in values
    ])
    result = {
        "status": "complete",
        "study": "four-parameter synthetic complex-spectrum inverse recovery",
        "manifest": str(args.manifest),
        "truth_case": args.truth_case,
        "parameter_order": names,
        "control_scales": scales.tolist(),
        "sectors": list(spec["sectors"]),
        "pathway_labels_by_time_sector": {
            str(ti): {sector: [pathway.label for pathway in selected_by_time[ti][sector]]
                      for sector in spec["sectors"]}
            for ti in range(len(times))
        },
        "initial_lambda": start_lam.tolist(),
        "truth_lambda": truth_lam.tolist(),
        "recovered_lambda": accepted_path[-1].tolist(),
        "initial_parameters": {name: float(base_map.params(start_lam)[name]) for name in names},
        "truth_parameters": {name: float(base_map.params(truth_lam)[name]) for name in names},
        "recovered_parameters": {name: float(base_map.params(accepted_path[-1])[name]) for name in names},
        "waiting_times": times.tolist(),
        "n_omega": int(args.n_omega),
        "frequency_range": [float(omega[0]), float(omega[-1])],
        "noise_fraction_of_target_rms": float(args.noise_fraction),
        "noise_std_per_real_or_imag_component": float(noise_std),
        "random_seed": int(args.seed),
        "accepted_updates": int(n_path-1),
        "attempt_count": len(attempts),
        "direct_evaluations_per_path_point": int(n_time),
        "relative_spectral_error_initial": float(np.linalg.norm(direct_stack[0]-observed_stack)/np.linalg.norm(observed_stack)),
        "relative_spectral_error_recovered_direct": float(np.linalg.norm(direct_stack[-1]-observed_stack)/np.linalg.norm(observed_stack)),
        "relative_spectral_error_recovered_sake_common_start": float(np.linalg.norm(sake_common_stack[-1]-observed_stack)/np.linalg.norm(observed_stack)),
        "relative_spectral_error_recovered_pt_common_start": float(np.linalg.norm(pt_common_stack[-1]-observed_stack)/np.linalg.norm(observed_stack)),
        "relative_spectral_error_recovered_pt_local_step": float(np.linalg.norm(pt_local_spectra[-1]-observed_stack)/np.linalg.norm(observed_stack)),
        "relative_spectral_error_recovered_exact_projection": float(np.linalg.norm(exact_common_stack[-1]-observed_stack)/np.linalg.norm(observed_stack)),
        "derivative_setup_seconds": float(derivative_seconds),
        "recovery_and_diagnostics_seconds": float(elapsed),
        "pt_diagnostics": pt_diagnostics,
        "attempts": attempts,
        "interpretation": "SAKE proposes trust-region updates using a recentered third-order chart; direct spectra determine acceptance. PT is evaluated along the same accepted path using a common-start polar-frame connection converted to raw pathway coordinates. Exact common-start projection is also retained as a closure/reference diagnostic.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"inverse_recovery.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(
        args.output_dir/"inverse_recovery_arrays.npz",
        omega_grid=omega, waiting_times=times, parameter_order=np.asarray(names),
        accepted_path_lambda=accepted_path,
        accepted_path_parameters=np.asarray([[base_map.params(point)[name] for name in names]
                                             for point in accepted_path]),
        truth_lambda=truth_lam, observed_spectra=observed_stack, exact_truth_spectra=truth_stack,
        direct_path_spectra=direct_stack,
        sake_local_path_spectra=local_sake_stack,
        sake_common_start_spectra=sake_common_stack,
        pt_common_start_spectra=pt_common_stack,
        pt_local_step_spectra=pt_local_spectra,
        exact_projection_spectra=exact_common_stack,
        sake_common_start_maps=sake_global_maps,
        pt_common_start_maps=pt_global_maps,
        pt_local_step_maps=pt_step_maps,
        exact_projection_maps=exact_global_maps,
        noise_std=np.asarray(noise_std),
    )
    (args.output_dir/"inverse_recovery_attempts.json").write_text(
        json.dumps(attempts, indent=2)+"\n", encoding="utf-8"
    )
    print(json.dumps({key: result[key] for key in (
        "initial_parameters", "truth_parameters", "recovered_parameters",
        "accepted_updates", "attempt_count", "relative_spectral_error_initial",
        "relative_spectral_error_recovered_direct", "relative_spectral_error_recovered_sake_common_start",
        "relative_spectral_error_recovered_pt_common_start", "recovery_and_diagnostics_seconds",
    )}, indent=2), flush=True)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT/"publication_artifacts/final_production_run/test_cases.json")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT/"publication_artifacts/final_production_run/results/inverse_recovery")
    parser.add_argument("--truth-case", default="mixed_opposed")
    parser.add_argument("--initial-lambda", type=float, nargs=4, default=(0.0, 0.0, 0.0, 0.0))
    parser.add_argument("--waiting-times", type=float, nargs="+")
    parser.add_argument("--n-omega", type=int, default=25)
    parser.add_argument("--noise-fraction", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--initial-radius", type=float, default=0.12)
    parser.add_argument("--maximum-radius", type=float, default=0.3)
    parser.add_argument("--minimum-radius", type=float, default=0.003)
    parser.add_argument("--max-iterations", type=int, default=12)
    parser.add_argument("--acceptance-threshold", type=float, default=0.05)
    parser.add_argument("--parameter-tolerance", type=float, default=1e-4)
    parser.add_argument("--optimizer-tolerance", type=float, default=1e-9)
    parser.add_argument("--lower-bounds", type=float, nargs=4, default=(0.0, 0.0, 0.0, 0.0),
                        help="Physical bounds in parameter_order; all dissipative rates remain nonnegative.")
    parser.add_argument("--upper-bounds", type=float, nargs=4, default=(0.2, 0.1, 0.1, 0.1))
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
