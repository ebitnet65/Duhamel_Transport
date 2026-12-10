#!/usr/bin/env python3
"""Replace the accepted inverse route by a shortest physical-model path.

The endpoint is the recovered endpoint from run_synthetic_inverse_recovery.py.
The route minimizes the discrete energy in the pullback metric induced by the
dimensionless Liouvillian embedding (Re/Im L divided by the mean optical
frequency).  The parameter coordinates are the same scaled controls used by
the inverse run.  Complex spectra are evaluated directly at each geodesic
vertex; parallel-transport diagnostics are computed along this route.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Liouville_geodesics as geodesics
import Liouville_pathway_parallel_transport as pathway_pt
import Liouville_transport_general as general
from exciton_dimer_model import exciton_dimer_model
from fit_v_system_transport_signal import pathway_signal_grid, pathway_state_grid_matrix


def physical_metric_backend(manifest: dict):
    """Build the four-control metric from H and square-root Lindblad jumps.

    This extends the repository's coupling/transfer/dephasing geometry to
    separate local site-dephasing channels. The jump-operator representation
    retains the nonlinear square-root dependence of physical noise amplitudes.
    """
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    names = manifest["parameter_order"]
    scales = jnp.asarray(manifest["control_scales"], dtype=float)
    ref = dict(manifest["reference_parameters"])
    omega_scale = float(0.5 * (ref["omega_1"] + ref["omega_2"]))
    def coordinates(q):
        params = dict(ref)
        for i, name in enumerate(names):
            params[name] = ref[name] + scales[i] * q[i]
        ident = jnp.eye(4, dtype=jnp.complex128)
        def op(i, j):
            return ident[:, i:i+1] @ ident[:, j:j+1].conj().T
        def projector(i):
            return op(i, i)
        h = (params["omega_1"]*projector(1) + params["omega_2"]*projector(2)
             + (params["omega_1"]+params["omega_2"]+params["anharmonicity"])*projector(3)
             + params["J_12"]*(op(1, 2)+op(2, 1)))
        delta = params["omega_2"]-params["omega_1"]
        beta = params["beta_12"] if "beta_12" in params else 1.0/params["temperature"]
        k12 = params["k_12"]*jnp.exp(-0.5*beta*delta)
        k21 = params["k_12"]*jnp.exp(+0.5*beta*delta)
        jumps = [
            jnp.sqrt(params["gamma_1"])*op(0, 1),
            jnp.sqrt(params["gamma_1"])*op(2, 3),
            jnp.sqrt(params["gamma_2"])*op(0, 2),
            jnp.sqrt(params["gamma_2"])*op(1, 3),
            jnp.sqrt(params["gamma_phi_1"])*(projector(1)+projector(3)),
            jnp.sqrt(params["gamma_phi_2"])*(projector(2)+projector(3)),
            jnp.sqrt(k12)*op(2, 1),
            jnp.sqrt(k21)*op(1, 2),
        ]
        # Dimensionless operator coordinates: H/omega_ref and
        # C/sqrt(omega_ref), so all embedding coordinates have common units.
        packed = [h/omega_scale] + [c/jnp.sqrt(omega_scale) for c in jumps]
        flat = jnp.concatenate([x.reshape(-1) for x in packed])
        return jnp.concatenate((jnp.real(flat), jnp.imag(flat)))

    def metric(q):
        jac = jax.jacfwd(coordinates)(q)
        return jac.T @ jac

    metric_jit = jax.jit(metric)
    def metric_np(q):
        return np.asarray(metric_jit(jnp.asarray(q, dtype=float)))
    metric_np(np.zeros(len(names)))  # compile before the optimizer
    return metric_np, omega_scale


def parameter_map(manifest: dict):
    ref = dict(manifest["reference_parameters"])
    names = tuple(manifest["parameter_order"])
    scales = manifest["control_scales"]
    controls = tuple(general.ControlSpec(name=n, reference_value=ref[n], scale=float(s))
                     for n, s in zip(names, scales, strict=True))
    return general.ParameterMap(reference_params=ref, controls=controls)


def rel_error(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-14))


def run(args):
    metadata = json.loads((args.results_dir / "inverse_recovery.json").read_text())
    manifest_path = Path(metadata["manifest"])
    manifest = json.loads(manifest_path.read_text())
    with np.load(args.results_dir / "inverse_recovery_arrays.npz") as z:
        prior = {k: z[k] for k in z.files}
    start = np.asarray(metadata["initial_lambda"], float)
    end = np.asarray(metadata["recovered_lambda"], float)
    times = np.asarray(metadata["waiting_times"], float)
    omega = prior["omega_grid"]
    observed = prior["observed_spectra"]
    metric, omega_scale = physical_metric_backend(manifest)

    # Scale bounds encode the original physical fit bounds; the path remains
    # inside the same admissible model domain.
    lower_physical = np.asarray([0.0, 0.0, 0.0, 0.0])
    upper_physical = np.asarray([0.2, 0.1, 0.1, 0.1])
    baseline = np.asarray([manifest["reference_parameters"][n]
                           for n in manifest["parameter_order"]])
    scales = np.asarray(manifest["control_scales"], float)
    bounds = list(zip((lower_physical-baseline)/scales,
                      (upper_physical-baseline)/scales, strict=True))

    started = time.perf_counter()
    result = geodesics.solve_discrete_geodesic(start, end, metric,
                                                n_vertices=args.vertices,
                                                bounds=bounds,
                                                options={"maxiter": args.maxiter})
    geodesic_seconds = time.perf_counter() - started
    if not result.success:
        raise RuntimeError(f"Geodesic solve failed: {result.message}")
    linear = geodesics.linear_path(start, end, args.vertices)

    model = exciton_dimer_model()
    pmap = parameter_map(manifest)
    spec = manifest["spectroscopy"]
    all_paths = general.canonical_pathways(spec["sectors"])
    direct_spectra = []
    frames = {}
    labels = {}
    for point in result.path:
        time_spectra = []
        for t2 in times:
            sig = pathway_signal_grid(model, pmap, point, omega, omega, all_paths,
                                      tau2=float(t2), eta=float(spec["eta"]))
            time_spectra.append(np.sum(sig, axis=1).reshape(len(omega), len(omega)))
        direct_spectra.append(time_spectra)
    direct_spectra = np.asarray(direct_spectra)

    # Parallel transport the independently selected RP/NRP pathway frames on
    # the geodesic itself, and retain route-specific subspace diagnostics.
    pt_diagnostics = {}
    for ti, t2 in enumerate(times):
        for sector in spec["sectors"]:
            candidates = general.canonical_pathways((sector,))
            base_states = pathway_state_grid_matrix(model, pmap, start, omega, omega,
                                                     candidates, tau2=float(t2), eta=float(spec["eta"]))
            selected, _names, _resids = general.select_independent_columns(
                base_states, [p.label for p in candidates],
                rtol=float(manifest["transport"]["pathway_basis_rtol"]))
            chosen = [candidates[i] for i in selected]
            frame_stack = np.asarray([
                pathway_state_grid_matrix(model, pmap, point, omega, omega, chosen,
                                          tau2=float(t2), eta=float(spec["eta"]))
                for point in result.path
            ])
            transported = pathway_pt.parallel_transport_pathway_frames(
                result.path, frames=frame_stack,
                rcond=float(manifest["transport"]["pathway_basis_rtol"]))
            key = f"t{ti}_{sector}"
            pt_diagnostics[key] = {
                "full_rank_along_path": bool(np.all(transported.frame_ranks == len(chosen))),
                "full_rank_adjacent_overlaps": bool(np.all(transported.overlap_ranks == len(chosen))),
                "max_principal_angle_rad": float(np.max(transported.principal_angles, initial=0.0)),
                "max_frame_condition": float(np.max(transported.frame_condition_numbers)),
                "max_transport_map_norm": float(np.max(np.linalg.norm(
                    transported.cumulative_transport_maps, axis=(-2, -1)))),
                "pathway_labels": [p.label for p in chosen],
            }
            frames[key] = frame_stack
            labels[key] = [p.label for p in chosen]

    target = observed
    linear_spectra = []
    for point in linear:
        rows = []
        for t2 in times:
            sig = pathway_signal_grid(model, pmap, point, omega, omega, all_paths,
                                      tau2=float(t2), eta=float(spec["eta"]))
            rows.append(np.sum(sig, axis=1).reshape(len(omega), len(omega)))
        linear_spectra.append(rows)
    linear_spectra = np.asarray(linear_spectra)
    errors_geo = np.asarray([rel_error(x, target) for x in direct_spectra])
    errors_linear = np.asarray([rel_error(x, target) for x in linear_spectra])
    physical_path = np.asarray([[manifest["reference_parameters"][n] +
                                 manifest["control_scales"][i]*q[i]
                                 for i, n in enumerate(manifest["parameter_order"])]
                                for q in result.path])
    payload = {
        "status": "complete",
        "study": "geodesic-constrained route for four-parameter synthetic inverse recovery",
        "source_inverse_results": str(args.results_dir),
        "truth_case": metadata["truth_case"],
        "metric": {
            "definition": "pullback Euclidean metric of the dimensionless Hamiltonian and Lindblad jump-operator embedding (H/omega_ref, C/sqrt(omega_ref))",
            "omega_ref": omega_scale,
            "coordinate_units": "dimensionless scaled controls from the inverse manifest",
            "normalization": "Hamiltonian divided by mean site transition frequency and every collapse operator divided by its square root; all ambient coordinates are dimensionless",
            "role": "intrinsic physical-model geometry; independent of waiting-time spectral information",
        },
        "endpoint_source": "fixed recovered endpoint of the same noisy inverse fit",
        "start_lambda": start.tolist(),
        "endpoint_lambda": end.tolist(),
        "vertices": int(args.vertices),
        "discrete_geodesic_energy": float(result.energy),
        "linear_path_energy": float(result.initial_energy),
        "relative_energy_reduction": float(result.relative_energy_reduction),
        "optimizer_iterations": int(result.iterations),
        "optimizer_function_evaluations": int(result.function_evaluations),
        "geodesic_solve_seconds": float(geodesic_seconds),
        "maximum_metric_condition_number": float(np.max(result.metric_condition_numbers)),
        "minimum_metric_determinant": float(np.min(result.metric_determinants)),
        "maximum_scaled_coordinate_deviation_from_linear": np.max(np.abs(result.path-linear), axis=0).tolist(),
        "relative_direct_spectral_error_at_endpoint": float(errors_geo[-1]),
        "relative_direct_spectral_error_along_geodesic": errors_geo.tolist(),
        "relative_direct_spectral_error_along_linear_path": errors_linear.tolist(),
        "parallel_transport_diagnostics": pt_diagnostics,
        "scientific_scope": "The endpoint and data fit are unchanged. This calculation constrains the connecting route to a minimum-energy discrete geodesic in the documented Liouvillian metric; it is a route comparison, not a new endpoint optimizer constrained to a geodesic family.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"geodesic_inverse_recovery.json").write_text(json.dumps(payload, indent=2)+"\n")
    arrays = dict(geodesic_lambda=result.path, linear_lambda=linear,
                  geodesic_parameters=physical_path, geodesic_direct_spectra=direct_spectra,
                  linear_direct_spectra=linear_spectra, observed_spectra=observed,
                  exact_truth_spectra=prior["exact_truth_spectra"], omega_grid=omega,
                  waiting_times=times, metric_determinants=result.metric_determinants,
                  metric_condition_numbers=result.metric_condition_numbers)
    for key, value in frames.items():
        arrays[f"frames_{key}"] = value
    np.savez_compressed(args.output_dir/"geodesic_inverse_recovery_arrays.npz", **arrays)
    print(json.dumps({k: payload[k] for k in ("discrete_geodesic_energy", "linear_path_energy",
        "relative_energy_reduction", "maximum_scaled_coordinate_deviation_from_linear",
        "relative_direct_spectral_error_at_endpoint", "geodesic_solve_seconds")}, indent=2))
    return payload


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--vertices", type=int, default=13)
    p.add_argument("--maxiter", type=int, default=250)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
