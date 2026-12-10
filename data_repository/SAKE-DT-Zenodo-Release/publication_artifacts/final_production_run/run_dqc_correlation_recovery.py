#!/usr/bin/env python3
"""Blind synthetic recovery of equal-strength correlated dimer dephasing."""
from __future__ import annotations

import argparse
import json
from math import factorial
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import Liouville_autodiff as autodiff
import Liouville_duhamel as duhamel
import Liouville_geodesics as geodesics
import Liouville_pathway_parallel_transport as transport
import Liouville_transport_general as general
from exciton_dimer_autodiff import jax_exciton_dimer_liouvillian
from exciton_dimer_model import exciton_dimer_model, exciton_dimer_parameter_map

SCALE = 0.02
ETA = 0.003
START = np.array([0.8, 0.0])
BOUNDS = ([0.3, -0.95], [2.0, 0.95])
OMEGA_LINEAR = np.linspace(0.92, 1.26, 61)
OMEGA_1 = np.array([0.993, 1.09, 1.187])
OMEGA_2 = np.linspace(2.0, 2.24, 41)
OMEGA_3 = np.array([0.95, 1.06, 1.17])


def jump_coordinates(q):
    gamma, xi = q
    return np.sqrt(gamma * np.array([1 + xi, 1 - xi]))


def rate_coordinates(amplitudes):
    common, differential = amplitudes**2
    total = common + differential
    return total / 2, (common - differential) / total


class Experiment:
    """Use the repository's signed pathways, transforming the DQC interval too."""

    def __init__(self):
        self.model = exciton_dimer_model()
        self.params = dict(exciton_dimer_parameter_map().reference_params)
        self.params.update(J_12=0.036, gamma_phi_1=0.0, gamma_phi_2=0.0)
        self.base = self.model.L(self.params)
        occupations = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        changes = (occupations[:, None, :] - occupations[None, :, :])
        d1, d2 = (changes[:, :, j].ravel(order="F") for j in range(2))
        self.local = np.diag(-0.5 * (d1**2 + d2**2))
        self.cross = np.diag(-d1 * d2)
        self.rho = self.model.rho0(self.params)
        mu = self.model.mu(self.params)
        components = self.model.mu_components(self.params)
        self.detect = general.vec(mu.T)
        self.linear_source = general.left_super(components[0]) @ self.rho
        self.paths = [
            tuple(general.interaction_super(*step, mu=mu, dipole_components=components)
                  for step in item.pathway)
            for item in general.canonical_pathways(("DQC",))
        ]

    def generator(self, q):
        return self.base + SCALE * q[0] * (self.local + q[1] * self.cross)

    def response(self, resolvents, sector):
        if sector == "linear":
            return (resolvents(OMEGA_LINEAR) @ self.linear_source)[..., None]
        g1, g2, g3 = [resolvents(-axis) for axis in (OMEGA_1, OMEGA_2, OMEGA_3)]
        return np.stack([
            np.einsum("cij,bjk,ak->cbai", g3 @ j3, g2 @ j2, g1 @ (j1 @ self.rho),
                      optimize=True).reshape(-1, 16)
            for j1, j2, j3 in self.paths
        ], axis=-1)

    def direct_frames(self, q, sector):
        generator = self.generator(q)
        return self.response(lambda axis: np.array([
            self.model.G(generator, w, ETA) for w in axis
        ]), sector)

    def signal(self, frames):
        return np.einsum("j,ajp->a", self.detect, frames)

    def chart(self, center, sectors, *, normal_coordinates=False):
        def differentiable_generator(q):
            return self.generator(rate_coordinates(q) if normal_coordinates else q)

        derivatives = autodiff.jax_liouvillian_derivatives_from_lambda(
            differentiable_generator, control_dimension=2, liouville_dimension=16,
            lam0=center, max_order=3,
        )

        def jets(axis):
            expansions = [duhamel.resolvent_derivative_expansion(
                derivatives, w, ETA, max_order=3) for w in axis]
            coefficients = {}
            for degree in range(4):
                for i in range(degree + 1):
                    j = degree - i
                    index = (0,) * i + (1,) * j
                    coefficients[i, j] = np.stack([
                        ([{(): e.value}, {(k,): v for k, v in e.first.items()},
                          e.second, e.third][degree][index]) / (factorial(i) * factorial(j))
                        for e in expansions
                    ])
            return coefficients

        def frequencies(sector):
            if sector == "linear":
                return {key: (value @ self.linear_source)[..., None]
                        for key, value in jets(OMEGA_LINEAR).items()}
            g1, g2, g3 = map(jets, (-OMEGA_1, -OMEGA_2, -OMEGA_3))
            result = {key: np.zeros((len(OMEGA_1)*len(OMEGA_2)*len(OMEGA_3),
                                     16, len(self.paths)), complex) for key in g1}
            for p, (j1, j2, j3) in enumerate(self.paths):
                for (i, j), a in g1.items():
                    for (k, l), b in g2.items():
                        if i+j+k+l > 3:
                            continue
                        for (m, n), c in g3.items():
                            key = (i+k+m, j+l+n)
                            if sum(key) <= 3:
                                result[key][..., p] += np.einsum(
                                    "cxy,byz,az->cbax", c @ j3, b @ j2, a @ (j1 @ self.rho),
                                    optimize=True).reshape(-1, 16)
            return result

        return {sector: frequencies(sector) for sector in sectors}


def real_stack(blocks):
    values = np.concatenate(blocks)
    return np.concatenate((values.real, values.imag))


def fit(experiment, sectors, observed, method):
    scales = {s: np.linalg.norm(observed[s]) for s in sectors}

    def residual(signals):
        return real_stack([(signals[s] - observed[s]) / scales[s] for s in sectors])

    def direct(q):
        return {s: experiment.signal(experiment.direct_frames(q, s)) for s in sectors}

    accepted_path = [START.tolist()]
    if method == "direct":
        result = least_squares(lambda q: residual(direct(q)), START, bounds=BOUNDS,
                               gtol=1e-12, ftol=1e-12, xtol=1e-12)
        q, iterations = result.x, result.nfev
    else:
        q = START.copy()
        radius = 0.20
        for iteration in range(30):
            use_geometry = method == "SAKE-DT"
            center = jump_coordinates(q) if use_geometry else q
            coefficients = {
                s: {key: experiment.signal(frame) for key, frame in values.items()}
                for s, values in experiment.chart(
                    center, sectors, normal_coordinates=use_geometry
                ).items()
            }

            def predict(step):
                return residual({s: sum(v * step[0]**i * step[1]**j
                                        for (i, j), v in coefficients[s].items())
                                 for s in sectors})

            lower = np.maximum(np.array(BOUNDS[0])-q, -radius)
            upper = np.minimum(np.array(BOUNDS[1])-q, radius)
            if use_geometry:
                # The physical metric is Euclidean up to an overall constant
                # in centered common/differential jump amplitude coordinates.
                lower = np.maximum(0.01 - center, -radius)
                upper = np.full(2, radius)
            step = least_squares(predict, [0.0, 0.0], bounds=(lower, upper),
                                 gtol=1e-12, ftol=1e-12, xtol=1e-12).x
            if np.linalg.norm(step) < 1e-8:
                break
            old = np.linalg.norm(residual(direct(q)))
            proposal = np.asarray(rate_coordinates(center + step)) if use_geometry else q + step
            valid = np.all(proposal >= BOUNDS[0]) and np.all(proposal <= BOUNDS[1])
            new = np.linalg.norm(residual(direct(proposal))) if valid else np.inf
            if new < old:
                q = proposal
                accepted_path.append(q.tolist())
            else:
                radius *= 0.5
                if radius < 1e-7:
                    break
        iterations = iteration + 1

    coefficients = experiment.chart(q, sectors)
    jacobian = np.column_stack([
        real_stack([experiment.signal(coefficients[s][key]) / scales[s] for s in sectors])
        for key in [(1, 0), (0, 1)]
    ])
    return {
        "q": q.tolist(),
        "relative_residual": float(np.linalg.norm(residual(direct(q))) / np.sqrt(len(sectors))),
        "singular_values": np.linalg.svd(jacobian, compute_uv=False).tolist(),
        "iterations": iterations,
        **({"accepted_path": accepted_path} if method != "direct" else {}),
    }


def route_diagnostics(experiment, endpoint, observed):
    """Apply the manuscript's fixed-endpoint SAKE-DT pathway transport."""
    def metric(q):
        # Ground-state coordinates are constant. The centered common and
        # differential occupation operators both have Frobenius norm sqrt(2).
        g, xi = q
        jac = np.array([[1+xi, g], [1-xi, -g]])
        return SCALE * jac.T @ np.diag(1/(4*g*np.array([1+xi, 1-xi]))) @ jac

    bounds = list(zip(*BOUNDS))
    result = geodesics.solve_discrete_geodesic(START, endpoint, metric,
                                               n_vertices=17, bounds=bounds)
    if not result.success:
        raise RuntimeError(result.message)
    flat = np.array([experiment.direct_frames(q, "dqc") for q in result.path])
    columns = flat.reshape(len(flat), -1, flat.shape[-1])
    selected, _, _ = general.select_independent_columns(
        columns[0], list(map(str, range(columns.shape[-1]))), rtol=1e-10)
    frames = columns[..., selected]
    unitary = transport.parallel_transport_pathway_frames(result.path, frames=frames)
    # Represent the full endpoint sum in the retained raw pathway frame.
    target_coeff, *_ = np.linalg.lstsq(frames[-1], columns[-1].sum(axis=-1), rcond=None)
    def polar_factor(frame):
        _, singular, vh = np.linalg.svd(frame, full_matrices=False)
        return vh.conj().T @ (singular[:, None] * vh)
    predicted = frames[0] @ np.linalg.solve(
        polar_factor(frames[0]), unitary.cumulative_transport_maps[-1].conj().T
        @ polar_factor(frames[-1]) @ target_coeff)
    transported = experiment.signal(predicted.reshape(-1, 16, 1))
    direct = experiment.signal(flat[-1])
    return {
        "endpoint_q": result.path[-1].tolist(),
        "vertices": len(result.path),
        "pathway_frame_rank": len(selected),
        "max_principal_angle_rad": float(np.max(unitary.principal_angles)),
        "common_reference_relative_error": float(np.linalg.norm(transported-direct)/np.linalg.norm(direct)),
        "common_reference_target_residual": float(np.linalg.norm(transported-observed)/np.linalg.norm(observed)),
    }


def residual_landscapes(experiment, observed):
    gamma = np.linspace(0.013, 0.038, 113)
    correlation = np.linspace(-0.85, 0.85, 121)

    def squared_residual(q, sector):
        target = observed[sector]
        signal = experiment.signal(experiment.direct_frames(q, sector))
        return (np.linalg.norm(signal - target) / np.linalg.norm(target)) ** 2

    linear = np.array([squared_residual((g / SCALE, 0), "linear") for g in gamma])
    dqc = np.array([
        [squared_residual((g / SCALE, xi), "dqc") for g in gamma]
        for xi in correlation
    ])
    return gamma, correlation, linear, dqc



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    experiment = Experiment()
    np.testing.assert_allclose(experiment.base, jax_exciton_dimer_liouvillian(experiment.params))
    print("Working on deterministic and noisy synthetic targets", flush=True)
    rows = []
    spectra = {s: [] for s in ('linear_exact', 'linear_observed', 'dqc_exact', 'dqc_observed')}
    for i, xi in enumerate((0.60, -0.55, 0.0)):
        truth = [1.30, xi]
        exact = {s: experiment.signal(experiment.direct_frames(truth, s))
                 for s in ("linear", "dqc")}
        for noise in (0.0, 0.01):
            rng = np.random.default_rng(2048+i)
            # Set complex RMS noise separately for each sector. The sqrt(2)
            # converts it to the standard deviation of each real/imaginary draw.
            observed = {s: v + noise * np.linalg.norm(v) / np.sqrt(2*v.size)
                        * (rng.standard_normal(v.shape) + 1j*rng.standard_normal(v.shape))
                        for s, v in exact.items()}
            row = {"truth_q": truth, "noise_rms_fraction": noise, "seed": 2048 + i}
            for sector in ("linear", "dqc"):
                spectra[f"{sector}_exact"].append(exact[sector])
                spectra[f"{sector}_observed"].append(observed[sector])
            if i == 0 and noise == 0.01:
                grid_gamma, grid_xi, linear_ms, dqc_ms = residual_landscapes(experiment, observed)
                landscape_case = len(rows)
            for sectors in (("linear",), ("dqc",), ("linear", "dqc")):
                key = "+".join(sectors)
                row[key] = {m: fit(experiment, sectors, observed, m) for m in ("direct", "SAKE")}
            row["linear+dqc"]["SAKE-DT"] = fit(
                experiment, ("linear", "dqc"), observed, "SAKE-DT")
            row["fixed_endpoint_transport"] = route_diagnostics(
                experiment, row["linear+dqc"]["SAKE-DT"]["q"], observed["dqc"])
            rows.append(row)
            print(json.dumps(row), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    metadata = {
        "gamma_scale": SCALE, "start_q": START.tolist(), "bounds_q": BOUNDS,
        "eta": ETA, "fixed_parameters": experiment.params,
        "landscape_case": landscape_case, "runs": rows,
    }
    args.output.write_text(json.dumps(metadata, indent=2) + "\n")
    np.savez_compressed(
        args.output.with_suffix(".npz"), **spectra,
        omega_linear=OMEGA_LINEAR, omega_1=OMEGA_1, omega_2=OMEGA_2, omega_3=OMEGA_3,
        landscape_gamma=grid_gamma, landscape_xi=grid_xi,
        landscape_linear_squared_residual=linear_ms,
        landscape_dqc_squared_residual=dqc_ms,
    )


if __name__ == "__main__":
    main()
