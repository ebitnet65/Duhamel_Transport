#!/usr/bin/env python3
"""Matched four-control exciton-dimer pathway transport benchmark.

Autodiff SAKE predicts target pathway states/spectra from one Duhamel chart.
Discrete parallel transport reports gauge-aligned pathway-frame evolution
along the same parameter route. PT is a frame-geometry diagnostic here, not
an independently defined spectrum predictor.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import platform
import sys
import time
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-money-run")

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Liouville_autodiff as autodiff
import Liouville_pathway_parallel_transport as pathway_pt
import Liouville_transport_general as general
from exciton_dimer_autodiff import jax_exciton_dimer_liouvillian
from exciton_dimer_model import exciton_dimer_model, exciton_dimer_parameter_map
from fit_v_system_transport_signal import (
    duhamel_transport_expansion_2d,
    pathway_signal_grid,
    pathway_state_grid_matrix,
    project_transport_derivative,
    transported_signal,
)

jax.config.update("jax_enable_x64", True)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(message: str) -> None:
    print(f"[{_now()}] {message}", flush=True)


def _relative_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(predicted) - np.asarray(actual)) /
                 max(float(np.linalg.norm(actual)), 1e-14))


def _timed_samples(fn, warmups: int, repeats: int):
    value = None
    for _ in range(warmups):
        value = fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        value = fn()
        samples.append(float(time.perf_counter() - start))
    values = np.asarray(samples, dtype=float)
    return value, {
        "samples_seconds": values.tolist(),
        "median_seconds": float(np.median(values)),
        "iqr_seconds": float(np.quantile(values, .75) - np.quantile(values, .25)),
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def _write_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temp.replace(path)


def _build_parameter_map(manifest: dict) -> general.ParameterMap:
    ref = dict(manifest["reference_parameters"])
    ref["temperature"] = 1.0 / ref.pop("beta_12")
    controls = tuple(
        general.ControlSpec(name=name, reference_value=ref[name], scale=scale)
        for name, scale in zip(manifest["parameter_order"], manifest["control_scales"], strict=True)
    )
    return general.ParameterMap(reference_params=ref, controls=controls)


def _polar_frame(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u, singular, vh = np.linalg.svd(np.asarray(matrix, dtype=complex), full_matrices=False)
    return u @ vh, singular


def _complex_metrics(z: np.ndarray) -> dict[str, float]:
    z = np.asarray(z)
    return {"real_l2": float(np.linalg.norm(z.real)),
            "imag_l2": float(np.linalg.norm(z.imag)),
            "complex_l2": float(np.linalg.norm(z))}


def _case_rows(manifest: dict) -> list[dict]:
    return list(manifest["test_cases"])


def run_study(manifest_path: Path, output_dir: Path, *, n_omega: int | None = None,
              max_cases: int | None = None, warmups: int | None = None,
              repeats: int | None = None, case_ids: list[str] | None = None) -> dict:
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = manifest["transport"]["timing_protocol"]
    warmups = protocol["warmup_count"] if warmups is None else warmups
    repeats = protocol["repeat_count"] if repeats is None else repeats
    if warmups < 0 or repeats < 1:
        raise ValueError("warmups must be >=0 and repeats >=1")
    spec = manifest["spectroscopy"]
    n_omega = spec["n_omega"] if n_omega is None else n_omega
    if n_omega < 2:
        raise ValueError("n_omega must be at least 2")
    omega = np.linspace(spec["omega_min"], spec["omega_max"], n_omega)
    times = [float(x) for x in spec["waiting_times"]]
    cases = _case_rows(manifest)
    if case_ids:
        if max_cases is not None:
            raise ValueError("use either --case-ids or --max-cases, not both")
        requested = set(case_ids)
        known = {row["id"] for row in cases}
        unknown = requested - known
        if unknown:
            raise ValueError(f"unknown case IDs: {sorted(unknown)}")
        cases = [row for row in cases if row["id"] in requested]
    if max_cases is not None:
        cases = cases[:max_cases]

    invocation = shlex.join([sys.executable, *sys.argv])
    implementation_hashes = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in (
            "fit_v_system_transport_signal.py",
            "Liouville_transport_general.py",
            "Liouville_pathway_parallel_transport.py",
            "exciton_dimer_model.py",
        )
    }
    signature_payload = {
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "implementation_sha256": implementation_hashes,
        "n_omega": n_omega, "max_cases": max_cases,
        "case_ids": case_ids, "warmups": warmups, "repeats": repeats,
    }
    run_signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
    progress_path = output_dir / "progress.json"
    result_path = output_dir / "money_run_results.json"
    checkpoint_path = output_dir / "money_run_arrays_checkpoint.npz"
    run_record_path = output_dir / "run_record.json"
    resumed = False
    completed_ids: set[str] = set()
    prior_result: dict[str, Any] | None = None
    arrays: dict[str, np.ndarray] = {"omega_grid": omega, "waiting_times": np.asarray(times)}
    if progress_path.exists():
        previous_progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if previous_progress.get("run_signature") != run_signature:
            raise ValueError("Existing progress has a different run signature; use a new output directory.")
        completed_ids = set(previous_progress.get("completed_cases", []))
        if result_path.exists():
            prior_result = json.loads(result_path.read_text(encoding="utf-8"))
            prior_result["test_cases"] = [
                row for row in prior_result.get("test_cases", [])
                if row.get("case_id") in completed_ids
            ]
        if checkpoint_path.exists():
            with np.load(checkpoint_path) as archive:
                arrays.update({key: np.asarray(archive[key]) for key in archive.files
                               if key not in {"omega_grid", "waiting_times"}})
        resumed = True

    if run_record_path.exists():
        run_record = json.loads(run_record_path.read_text(encoding="utf-8"))
        if run_record.get("run_signature") != run_signature:
            raise ValueError("Existing run record has a different run signature; use a new output directory.")
    else:
        run_record = {"run_signature": run_signature,
                      "configuration_hash": signature_payload["manifest_sha256"],
                      "driver_hash": signature_payload["driver_sha256"],
                      "implementation_hashes": implementation_hashes,
                      "first_start_time_utc": _now(), "invocations": []}
    run_record["invocations"].append({"command": invocation, "start_time_utc": _now(),
                                      "resumed": resumed})
    run_record["last_status"] = "running"
    _write_json_atomic(run_record_path, run_record)

    progress = {
        "status": "running", "run_signature": run_signature,
        "configuration_hash": signature_payload["manifest_sha256"],
        "driver_hash": signature_payload["driver_sha256"],
        "implementation_hashes": implementation_hashes,
        "invocation": invocation,
        "started_at_utc": _now(), "completed_cases": sorted(completed_ids),
        "completed_case_times": [], "current_case": None,
        "current_waiting_time": None, "stage": "startup", "resumed": resumed,
        "last_update_utc": _now(),
    }
    _write_json_atomic(progress_path, progress)

    result = prior_result or {
        "schema_version": 1, "study": manifest["study"],
        "start_time_utc": run_record["first_start_time_utc"],
        "manifest_path": str(manifest_path), "configuration_hash": signature_payload["manifest_sha256"],
        "driver_hash": signature_payload["driver_sha256"],
        "implementation_hashes": implementation_hashes,
        "run_signature": run_signature, "command": invocation,
        "config": manifest, "runtime": {}, "reference_setup_timings": {},
        "test_cases": [], "status": "running",
        "interpretation_guardrail": manifest["comparison_guardrail"],
    }
    progress["stage"] = "JAX derivatives"
    progress["last_update_utc"] = _now()
    _write_json_atomic(progress_path, progress)

    model = exciton_dimer_model()
    pmap = _build_parameter_map(manifest)
    sectors = tuple(spec["sectors"])
    all_paths = general.canonical_pathways(sectors)
    n_quad = int(manifest["transport"]["duhamel_n_quad"])
    max_order = max(manifest["transport"]["sake_orders"])
    rcond = float(manifest["transport"]["projection_rcond"])
    basis_rtol = float(manifest["transport"]["pathway_basis_rtol"])
    refinement_factors = tuple(manifest["transport"]["parallel_transport_refinement_factors"])
    eta = float(spec["eta"])

    _log("starting JAX Liouvillian derivatives")
    derivative_fn = lambda: autodiff.jax_liouvillian_derivatives(
        jax_exciton_dimer_liouvillian, pmap, liouville_dimension=16, max_order=max_order)
    derivative_start = time.perf_counter()
    derivatives = derivative_fn()
    jax_derivative_seconds = float(time.perf_counter() - derivative_start)
    _log(f"JAX derivatives ready in {jax_derivative_seconds:.3f} s")
    result["runtime"] = {"python": platform.python_version(), "numpy": np.__version__,
                         "jax": getattr(jax, "__version__", "unknown"),
                         "platform": platform.platform(),
                         "n_omega_actual": n_omega,
                         "jax_derivative_seconds_cold_single_shot": jax_derivative_seconds,
                         "timing_protocol": {"warmups": warmups, "repeats": repeats,
                                              "summary": "median and IQR, raw samples retained"}}
    result["status"] = "running"
    _write_json_atomic(result_path, result)

    # Build one fixed reduced pathway basis and one SAKE chart per sector/t2.
    basis_data: dict[float, list[dict]] = {}
    basis_timings: dict[str, Any] = {}
    expansions: dict[float, list[dict]] = {}
    expansion_timings: dict[str, Any] = {}
    zero = pmap.zero()
    for t2 in times:
        _log(f"building reference basis at t2={t2:g}")
        progress.update({"stage": f"reference setup t2={t2:g}", "last_update_utc": _now()})
        _write_json_atomic(progress_path, progress)
        rows = []
        for sector in sectors:
            candidates = general.canonical_pathways((sector,))
            def choose_basis():
                candidate_states = pathway_state_grid_matrix(
                    model, pmap, zero, omega, omega, candidates, tau2=t2, eta=eta)
                indices, _labels, residuals = general.select_independent_columns(
                    candidate_states, [item.label for item in candidates], rtol=basis_rtol)
                return [candidates[i] for i in indices], residuals
            (selected, candidate_residuals), timing = _timed_samples(
                choose_basis, warmups, repeats)
            ref_sig, ref_sig_time = _timed_samples(
                lambda: pathway_signal_grid(model, pmap, zero, omega, omega, selected,
                                            tau2=t2, eta=eta), warmups, repeats)
            ref_state, ref_state_time = _timed_samples(
                lambda: pathway_state_grid_matrix(model, pmap, zero, omega, omega,
                                                  selected, tau2=t2, eta=eta),
                warmups, repeats)
            expansion_tick = time.perf_counter()
            exp = duhamel_transport_expansion_2d(
                model, pmap, omega, omega, selected,
                liouvillian_derivatives=derivatives, tau2=t2, eta=eta,
                n_quad=n_quad, max_order=max_order, rcond=rcond)
            expansion_elapsed = float(time.perf_counter() - expansion_tick)
            timing_record = {"basis_selection": timing, "reference_signals": ref_sig_time,
                             "reference_states": ref_state_time,
                             "sake_expansion_setup_cold_single_shot": {
                                 "elapsed_seconds": expansion_elapsed}}
            rows.append({"sector": sector, "pathways": selected,
                         "reference_signal": ref_sig, "reference_state": ref_state,
                         "expansion": exp,
                         "candidate_pathway_residuals": np.asarray(candidate_residuals)})
            basis_timings[f"t2_{t2:g}_{sector}"] = timing_record
            _log(f"  {sector}: {len(selected)} retained pathways; expansion {expansion_elapsed:.3f} s")
        basis_data[t2] = rows

    result["reference_setup_timings"] = basis_timings
    result["status"] = "running"
    _write_json_atomic(result_path, result)
    _write_npz_atomic(checkpoint_path, arrays)
    csv_rows: list[dict[str, Any]] = []

    for case_index, case in enumerate(cases):
        case_id = case["id"]
        if case_id in completed_ids:
            _log(f"skipping completed case on resume: {case_id}")
            continue
        lam = np.asarray(case["scaled_displacement"], dtype=float)
        target_params = pmap.params(lam)
        case_record: dict[str, Any] = {
            "case_id": case_id, "scaled_displacement": lam.tolist(),
            "target_parameters": {k: float(target_params[k]) for k in manifest["parameter_order"]},
            "waiting_times": [],
        }
        result["test_cases"].append(case_record)
        progress["current_case"] = case_id
        progress["current_waiting_time"] = None
        progress["stage"] = "case setup"
        progress["last_update_utc"] = _now()
        _write_json_atomic(progress_path, progress)
        _log(f"case {case_index + 1}/{len(cases)}: {case_id}, lambda={lam.tolist()}")

        for t_index, t2 in enumerate(times):
            progress.update({"current_waiting_time": t2, "stage": "target evaluation and transport",
                             "last_update_utc": _now()})
            _write_json_atomic(progress_path, progress)
            sector_data = basis_data[t2]
            target_full_signals, direct_full_timing = _timed_samples(
                lambda: pathway_signal_grid(model, pmap, lam, omega, omega, all_paths,
                                            tau2=t2, eta=eta), warmups, repeats)
            direct_by_sector = {}
            target_state_by_sector = {}
            exact_t_by_sector = {}
            projected_signals = {}
            projection_residuals = {}
            for row in sector_data:
                sector = row["sector"]
                selected = row["pathways"]
                direct_by_sector[sector] = pathway_signal_grid(
                    model, pmap, lam, omega, omega, selected, tau2=t2, eta=eta)
                target_state_by_sector[sector] = pathway_state_grid_matrix(
                    model, pmap, lam, omega, omega, selected, tau2=t2, eta=eta)
                t_exact, projection_residuals[sector] = project_transport_derivative(
                    row["reference_state"], target_state_by_sector[sector], rcond=rcond)
                exact_t_by_sector[sector] = t_exact
                predicted_projected = row["reference_signal"] @ (t_exact.T @ np.ones(len(selected), dtype=complex))
                projected_signals[sector] = predicted_projected.reshape(n_omega, n_omega)

            direct_by_sector_sum = {s: np.sum(v, axis=1).reshape(n_omega, n_omega)
                                    for s, v in direct_by_sector.items()}
            direct_combined = np.sum(target_full_signals, axis=1).reshape(n_omega, n_omega)
            full_sector_spectra = {
                sector: np.sum(target_full_signals[:, [i for i, item in enumerate(all_paths)
                                                       if item.sector == sector]], axis=1)
                         .reshape(n_omega, n_omega)
                for sector in sectors
            }
            projected_combined = sum(projected_signals.values())
            projection_floor = _relative_error(direct_combined, projected_combined)
            sake_orders: dict[str, Any] = {}
            sake_spectra: dict[int, np.ndarray] = {}
            sake_sector_spectra: dict[int, dict[str, np.ndarray]] = {}
            for order in manifest["transport"]["sake_orders"]:
                def eval_order(order=order):
                    per_sector = {}
                    for row in sector_data:
                        per_sector[row["sector"]] = transported_signal(
                            row["reference_signal"], row["expansion"], lam, order=order
                        ).reshape(n_omega, n_omega)
                    return per_sector
                per_sector_prediction, timing = _timed_samples(eval_order, warmups, repeats)
                prediction = sum(per_sector_prediction.values())
                sake_spectra[order] = prediction
                sake_sector_spectra[order] = per_sector_prediction
                sake_transport_by_sector = {
                    row["sector"]: row["expansion"].evaluate(lam, order=order)
                    for row in sector_data
                }
                exact_transport_norm_sq = sum(float(np.linalg.norm(exact_t_by_sector[s]) ** 2)
                                              for s in exact_t_by_sector)
                transport_error = float(np.sqrt(sum(
                    np.linalg.norm(sake_transport_by_sector[s] - exact_t_by_sector[s]) ** 2
                    for s in exact_t_by_sector
                )) / max(np.sqrt(exact_transport_norm_sq), 1e-14))
                reconstructed_states = [
                    row["reference_state"] @ sake_transport_by_sector[row["sector"]].T
                    for row in sector_data
                ]
                target_states = [target_state_by_sector[row["sector"]] for row in sector_data]
                sake_state_error = float(np.linalg.norm(np.concatenate([
                    (predicted - exact).ravel() for predicted, exact in zip(
                        reconstructed_states, target_states, strict=True)
                ])) / max(np.linalg.norm(np.concatenate([x.ravel() for x in target_states])), 1e-14))
                sake_orders[f"order_{order}"] = {
                    "spectrum_error_vs_direct": _relative_error(direct_combined, prediction),
                    "truncation_error_vs_projected_target": _relative_error(projected_combined, prediction),
                    "transport_matrix_error_vs_direct_projection": transport_error,
                    "pathway_state_error_vs_direct_target": sake_state_error,
                    "sector_spectrum_errors_vs_direct": {
                        sector: _relative_error(full_sector_spectra[sector], per_sector_prediction[sector])
                        for sector in sectors
                    },
                    "timing": timing,
                }

            # PT keeps each RP/NRP sector separate, using exactly the same
            # reduced channels and after-G3 2D response state as SAKE.
            pt_records: dict[str, Any] = {}
            for row in sector_data:
                sector = row["sector"]
                selected = row["pathways"]
                # Build the full square after-G3 2D frame, matching the pixel
                # ordering and quadrature weights in the SAKE pathway-state matrix.
                frame_fn = lambda point, selected=selected, t2=t2: pathway_state_grid_matrix(
                    model, pmap, point, omega, omega, selected, tau2=t2, eta=eta)
                sector_pt = {}
                for factor in refinement_factors:
                    path = np.asarray([np.zeros_like(lam), lam], dtype=float)
                    path = pathway_pt.refine_piecewise_linear_path(path, factor)
                    frame_tick = time.perf_counter()
                    frame_stack = np.asarray([frame_fn(x) for x in path], dtype=complex)
                    frame_build_elapsed = float(time.perf_counter() - frame_tick)
                    map_samples = []
                    final_pt = None
                    for _ in range(warmups):
                        final_pt = pathway_pt.parallel_transport_pathway_frames(
                            path, frames=frame_stack, rcond=basis_rtol)
                    for _ in range(repeats):
                        tick = time.perf_counter()
                        final_pt = pathway_pt.parallel_transport_pathway_frames(
                            path, frames=frame_stack, rcond=basis_rtol)
                        map_elapsed = time.perf_counter() - tick
                        map_samples.append(float(map_elapsed))
                    assert final_pt is not None
                    direct_endpoint_frame, _ = _polar_frame(frame_stack[-1])
                    reference_frame, _ = _polar_frame(frame_stack[0])
                    direct_overlap = direct_endpoint_frame.conj().T @ reference_frame
                    direct_overlap_polar, _ = _polar_frame(direct_overlap)
                    label = f"case_{case_index:02d}_t_{t_index:02d}_{sector}_r_{factor}"
                    arrays[f"{label}_transport_real"] = final_pt.final_transport.real
                    arrays[f"{label}_transport_imag"] = final_pt.final_transport.imag
                    arrays[f"{label}_aligned_frame_real"] = final_pt.final_frame.real
                    arrays[f"{label}_aligned_frame_imag"] = final_pt.final_frame.imag
                    arrays[f"{label}_principal_angles"] = final_pt.principal_angles
                    arrays[f"{label}_local_transport_maps_real"] = final_pt.local_transport_maps.real
                    arrays[f"{label}_local_transport_maps_imag"] = final_pt.local_transport_maps.imag
                    sector_pt[str(factor)] = {
                        "path_vertices": int(path.shape[0]),
                        "max_principal_angle_rad": float(np.max(final_pt.principal_angles, initial=0.0)),
                        "max_frame_condition": float(np.max(final_pt.frame_condition_numbers)),
                        "max_overlap_condition": float(np.max(final_pt.overlap_condition_numbers, initial=1.0)),
                        "max_local_unitarity_error": float(np.max(final_pt.local_unitarity_errors, initial=0.0)),
                        "max_cumulative_gram_error": float(np.max(final_pt.cumulative_gram_errors, initial=0.0)),
                        "transport_map_distance_from_direct_one_step": float(
                            np.linalg.norm(final_pt.final_transport - direct_overlap_polar, ord="fro")),
                        "frame_build_timing_cold_single_shot": {"elapsed_seconds": frame_build_elapsed},
                        "transport_composition_timing": _summarize_samples(map_samples),
                    }
                    if case_id == "reference":
                        sector_pt[str(factor)]["identity_error"] = float(
                            np.linalg.norm(final_pt.final_transport - np.eye(len(selected)), ord="fro"))
                        if sector_pt[str(factor)]["identity_error"] > 1e-9:
                            raise RuntimeError(f"parallel-transport constant-path identity failed: {sector}")
                factor_values = [sector_pt[str(f)] for f in refinement_factors]
                for coarse, fine in zip(factor_values[:-1], factor_values[1:], strict=True):
                    # The full matrices are archived in NPZ; report refinement
                    # map/frame diagnostics from the PT API in summary below.
                    pass
                # Rebuild refinement comparison values from archived final
                # matrices, retaining the gauge-fixed common start frame.
                for pair in zip(refinement_factors[:-1], refinement_factors[1:], strict=True):
                    c, f = pair
                    ck = f"case_{case_index:02d}_t_{t_index:02d}_{sector}_r_{c}_transport_"
                    fk = f"case_{case_index:02d}_t_{t_index:02d}_{sector}_r_{f}_transport_"
                    tc = arrays[ck + "real"] + 1j * arrays[ck + "imag"]
                    tf = arrays[fk + "real"] + 1j * arrays[fk + "imag"]
                    sector_pt[str(f)]["successive_transport_error_from_previous_refinement"] = float(
                        np.linalg.norm(tf - tc, ord="fro"))
                    ck = f"case_{case_index:02d}_t_{t_index:02d}_{sector}_r_{c}_aligned_frame_"
                    fk = f"case_{case_index:02d}_t_{t_index:02d}_{sector}_r_{f}_aligned_frame_"
                    qc = arrays[ck + "real"] + 1j * arrays[ck + "imag"]
                    qf = arrays[fk + "real"] + 1j * arrays[fk + "imag"]
                    sector_pt[str(f)]["successive_ambient_frame_error_from_previous_refinement"] = float(
                        np.linalg.norm(qf - qc, ord="fro"))
                pt_records[sector] = sector_pt

            direct_spectrum_by_sector = {**full_sector_spectra, "combined": direct_combined}
            arrays[f"case_{case_index:02d}_t_{t_index:02d}_direct_RP"] = direct_spectrum_by_sector["RP"]
            arrays[f"case_{case_index:02d}_t_{t_index:02d}_direct_NRP"] = direct_spectrum_by_sector["NRP"]
            arrays[f"case_{case_index:02d}_t_{t_index:02d}_direct_combined"] = direct_combined
            arrays[f"case_{case_index:02d}_t_{t_index:02d}_projected_combined"] = projected_combined
            arrays[f"case_{case_index:02d}_t_{t_index:02d}_sake_order1"] = sake_spectra[1]
            arrays[f"case_{case_index:02d}_t_{t_index:02d}_sake_order2"] = sake_spectra[2]
            arrays[f"case_{case_index:02d}_t_{t_index:02d}_sake_order3"] = sake_spectra[3]
            arrays[f"case_{case_index:02d}_t_{t_index:02d}_direct_residual_order3"] = sake_spectra[3] - direct_combined
            for order in manifest["transport"]["sake_orders"]:
                for sector in sectors:
                    arrays[f"case_{case_index:02d}_t_{t_index:02d}_sake_order{order}_{sector}"] = sake_sector_spectra[order][sector]

            row_record = {
                "waiting_time": t2,
                "projection_floor_complex_l2": projection_floor,
                "state_projection_error": float(np.linalg.norm(np.concatenate([
                    (row["reference_state"] @ exact_t_by_sector[row["sector"]].T - target_state_by_sector[row["sector"]]).ravel()
                    for row in sector_data])) / max(np.linalg.norm(np.concatenate([
                    target_state_by_sector[row["sector"]].ravel() for row in sector_data])), 1e-14)),
                "direct_target_spectrum_timing": direct_full_timing,
                "sake": sake_orders,
                "parallel_transport": pt_records,
                "spectrum_norms": {"direct_combined": _complex_metrics(direct_combined),
                                   "sake_order3": _complex_metrics(sake_spectra[3]),
                                   "order3_residual": _complex_metrics(sake_spectra[3]-direct_combined)},
                "sector_projection_residuals": {s: np.asarray(v).tolist() for s, v in projection_residuals.items()},
            }
            case_record["waiting_times"].append(row_record)
            progress["current_waiting_time"] = t2
            progress["completed_case_times"].append({"case_id": case_id, "t2": t2})
            progress["stage"] = "case-time checkpoint"
            progress["last_update_utc"] = _now()
            _write_json_atomic(result_path, result)
            _write_npz_atomic(checkpoint_path, arrays)
            _write_json_atomic(progress_path, progress)
            for order_str, order_metrics in sake_orders.items():
                csv_rows.append({
                    "case_id": case_id, "t2": t2,
                    "J12": target_params["J_12"], "k12": target_params["k_12"],
                    "gamma_phi_1": target_params["gamma_phi_1"],
                    "gamma_phi_2": target_params["gamma_phi_2"],
                    "sake_order": int(order_str.split("_")[1]),
                    "projection_floor": projection_floor,
                    "sake_spectrum_error": order_metrics["spectrum_error_vs_direct"],
                    "sake_truncation_error": order_metrics["truncation_error_vs_projected_target"],
                    "sake_transport_matrix_error": order_metrics["transport_matrix_error_vs_direct_projection"],
                    "sake_online_median_s": order_metrics["timing"]["median_seconds"],
                    "sake_online_iqr_s": order_metrics["timing"]["iqr_seconds"],
                    "pt_refinement": "1 2 4 8",
                    "pt_sector_max_angle_rad": max(
                        x["max_principal_angle_rad"] for sec in pt_records.values()
                        for x in sec.values()),
                    "pt_sector_max_gram_error": max(
                        x["max_cumulative_gram_error"] for sec in pt_records.values()
                        for x in sec.values()),
                })
            _log(f"  t2={t2:g}: projection floor={projection_floor:.3e}; "
                 + ", ".join(f"{k} {v['spectrum_error_vs_direct']:.3e}" for k, v in sake_orders.items()))

        progress["completed_cases"].append(case_id)
        progress["current_case"] = None
        progress["current_waiting_time"] = None
        progress["last_update_utc"] = _now()
        # Checkpoint numerical products and completed records after each case.
        result["status"] = "running"
        _write_json_atomic(result_path, result)
        _write_npz_atomic(checkpoint_path, arrays)
        _write_json_atomic(progress_path, progress)
        _log(f"completed case {case_id}; checkpoint saved")

    result["status"] = "complete"
    result["stop_time_utc"] = _now()
    progress.update({"status": "complete", "current_case": None, "last_update_utc": _now()})
    run_record["last_status"] = "complete"
    run_record["completed_time_utc"] = _now()
    _write_json_atomic(run_record_path, run_record)
    _write_json_atomic(result_path, result)
    _write_npz_atomic(output_dir / "money_run_arrays.npz", arrays)
    # Derive a complete CSV from checkpointed JSON so a resumed run includes
    # the rows produced by prior invocations.
    csv_rows = []
    for completed_case in result["test_cases"]:
        for time_record in completed_case["waiting_times"]:
            pt = time_record["parallel_transport"]
            pt_values = [v for sector_values in pt.values() for v in sector_values.values()]
            for order_str, order_metrics in time_record["sake"].items():
                csv_rows.append({
                    "case_id": completed_case["case_id"],
                    "t2": time_record["waiting_time"],
                    "J12": completed_case["target_parameters"]["J_12"],
                    "k12": completed_case["target_parameters"]["k_12"],
                    "gamma_phi_1": completed_case["target_parameters"]["gamma_phi_1"],
                    "gamma_phi_2": completed_case["target_parameters"]["gamma_phi_2"],
                    "sake_order": int(order_str.split("_")[1]),
                    "projection_floor": time_record["projection_floor_complex_l2"],
                    "sake_spectrum_error": order_metrics["spectrum_error_vs_direct"],
                    "sake_truncation_error": order_metrics["truncation_error_vs_projected_target"],
                    "sake_transport_matrix_error": order_metrics["transport_matrix_error_vs_direct_projection"],
                    "sake_online_median_s": order_metrics["timing"]["median_seconds"],
                    "sake_online_iqr_s": order_metrics["timing"]["iqr_seconds"],
                    "pt_refinement": "1 2 4 8",
                    "pt_sector_max_angle_rad": max(x["max_principal_angle_rad"] for x in pt_values),
                    "pt_sector_max_gram_error": max(x["max_cumulative_gram_error"] for x in pt_values),
                })
    with (output_dir / "money_run_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    _write_json_atomic(progress_path, progress)
    (output_dir / "money_run_arrays_checkpoint.npz").unlink(missing_ok=True)
    _log(f"completed all {len(cases)} cases; output={output_dir}")
    return result


def _summarize_samples(values: list[float]) -> dict[str, Any]:
    v = np.asarray(values, dtype=float)
    return {"samples_seconds": v.tolist(), "median_seconds": float(np.median(v)),
            "iqr_seconds": float(np.quantile(v, .75) - np.quantile(v, .25))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("publication_artifacts/final_production_run/test_cases.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-omega", type=int, default=None)
    parser.add_argument("--max-cases", type=int, default=None,
                        help="Run only the first N manifest cases for smoke/preview calculations.")
    parser.add_argument("--case-ids", nargs="+", default=None,
                        help="Run specific manifest case IDs (smoke/diagnostic use).")
    parser.add_argument("--warmups", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    args = parser.parse_args()
    run_study(args.manifest, args.output_dir, n_omega=args.n_omega,
              max_cases=args.max_cases, warmups=args.warmups, repeats=args.repeats,
              case_ids=args.case_ids)


if __name__ == "__main__":
    main()
