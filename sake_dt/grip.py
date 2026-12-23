"""GRIP: an opt-in, response-preserving physicality check/projection.

The endpoint is a fitted or phenomenological parameter vector.  GRIP
minimizes prediction distance to that endpoint, not residual to data.
It does not establish that a model is correct, or that a projection is
unique. All constraints must describe the chosen model and coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import minimize

from spectral_observability import (
    apply_residual_weights, observable_jacobian, real_observation,
)

Array = np.ndarray


@dataclass(frozen=True)
class PhysicalSet:
    """Model-specific feasible set: margins(q) >= 0, box bounds, and a seed.

    Optional check(q, tol) supplies an independent physicality test (e.g.
    eigenvalues rather than a determinant). The seed must be feasible.
    The check is a verifier, not an optimizer constraint: encode all
    required inequalities in margins/bounds. Bounds and margin tolerances
    are in the caller's supplied coordinates.
    """
    seed: Array
    margins: Callable[[Array], Array] | None = None
    margin_jacobian: Callable[[Array], Array] | None = None
    bounds: tuple[tuple[float | None, float | None], ...] | None = None
    check: Callable[[Array, float], bool] | None = None

    def is_physical(self, q: Array, tol: float = 1e-9) -> bool:
        q = np.asarray(q, dtype=float)
        if q.shape != np.shape(self.seed) or not np.isfinite(q).all():
            return False
        if self.bounds is not None:
            if len(self.bounds) != q.size:
                raise ValueError("bounds must match parameter dimension")
            for value, (lower, upper) in zip(q, self.bounds):
                if (lower is not None and value < lower-tol or
                    upper is not None and value > upper+tol):
                    return False
        if self.margins is not None:
            margins = np.asarray(self.margins(q), dtype=float)
            if not np.all(np.isfinite(margins)) or np.any(margins < -tol):
                return False
        return self.check is None or bool(self.check(q, tol))


def correlation_matrix3(q: Array) -> Array:
    """Unit-diagonal real correlation matrix in (r12, r13, r23) order."""
    a, b, c = np.asarray(q, dtype=float)
    return np.array([[1., a, b], [a, 1., c], [b, c, 1.]])


def correlation3_set(bounds=(-1., 1.)) -> PhysicalSet:
    """Fixed-positive-diagonal 3x3 real covariance cone in correlation coordinates.

    C = diag(sqrt(v)) R diag(sqrt(v)), v_i > 0 fixed. Congruence
    makes R >= 0 equivalent to C >= 0. The box and determinant give
    all nontrivial principal-minor constraints; an eigenvalue check
    verifies physicality independently. Other GKSL conditions, if
    relevant, must be separately enforced in the model.
    """
    lo, hi = bounds
    if not -1 <= lo <= 0 <= hi <= 1:
        raise ValueError("correlation bounds must lie in [-1,1] and contain zero")

    def margins(q):
        a, b, c = q
        return np.array([1+2*a*b*c-a*a-b*b-c*c])

    def jacobian(q):
        a, b, c = q
        return np.array([[2*(b*c-a), 2*(a*c-b), 2*(a*b-c)]])

    return PhysicalSet(
        seed=np.zeros(3), margins=margins, margin_jacobian=jacobian,
        bounds=((lo, hi),)*3,
        check=lambda q, tol: np.linalg.eigvalsh(correlation_matrix3(q))[0] >= -tol,
    )


@dataclass(frozen=True)
class ProjectionPoint:
    parameters: Array
    prediction_distance_squared: float
    local_distance_squared: float
    data_residual_squared: float | None
    delta_data_residual_squared: float | None
    physical: bool
    solver_message: str


@dataclass(frozen=True)
class GRIPResult:
    original: ProjectionPoint
    local: ProjectionPoint
    nonlinear: ProjectionPoint | None
    metric: Array
    singular_values: Array
    rank: int
    rank_threshold: float
    status: str

    @property
    def selected(self) -> ProjectionPoint:
        """Nonlinear projection if requested; otherwise the local projection."""
        return self.nonlinear if self.nonlinear is not None else self.local

    @property
    def endpoint(self) -> Array:
        return self.selected.parameters.copy()

    def to_dict(self):
        def point(p):
            return None if p is None else {
                **p.__dict__, "parameters": p.parameters.tolist(),
            }
        return {
            "original": point(self.original), "local": point(self.local),
            "nonlinear": point(self.nonlinear), "selected": point(self.selected),
            "metric": self.metric.tolist(),
            "singular_values": self.singular_values.tolist(),
            "rank": self.rank, "rank_threshold": self.rank_threshold,
            "status": self.status,
        }


def project_endpoint(
    observable: Callable[[Array], Array],
    endpoint: Array,
    physical_set: PhysicalSet,
    *,
    jacobian_fn: Callable[[Array], Array] | None = None,
    weights: Array | float | None = None,
    observed: Array | None = None,
    nonlinear: bool = True,
    feasibility_tol: float = 1e-9,
    rank_rtol: float = 1e-10,
    maxiter: int = 500,
    ftol: float = 1e-12,
) -> GRIPResult:
    """Check and, if necessary, project an endpoint using the SAKE-DT response.

    Uses the existing real/imaginary residual ordering; supply W (a
    whitening *factor* if known), not a precision matrix. If omitted,
    the Jacobian comes from the package's JAX observability interface.
    Explicit Jacobians must have shape observable.shape + (n_parameters,)
    and match the observable's complex/real representation.

    Local objective: ||W J(q0) (q-q0)||^2.
    Nonlinear objective: ||W (O(q)-O(q0))||^2.
    The optional observed data are diagnostic only, never the objective.
    No ridge, inverse metric, or update of the input endpoint is used.
    Rank is numerical in the supplied coordinates. With a null space,
    selected minimizers can depend on the seed and are not unique in general.
    The formal observable must be well defined at q0 and at optimizer trial
    points (which may be infeasible). A GKSL-only forward solver must not
    be used outside its domain. Solver failures raise rather than silently
    releasing a projected endpoint.
    Nonlinear SLSQP is a local optimization, not a global certificate.
    """
    q0 = np.asarray(endpoint, dtype=float).copy()
    if (q0.ndim != 1 or q0.size == 0 or not np.isfinite(q0).all() or
        not np.isfinite([rank_rtol, feasibility_tol, ftol]).all() or
        not 0 <= rank_rtol < 1 or feasibility_tol < 0 or maxiter < 1 or ftol <= 0):
        raise ValueError("invalid endpoint or solver tolerances")
    seed = np.asarray(physical_set.seed, dtype=float)
    if seed.shape != q0.shape or not physical_set.is_physical(seed, feasibility_tol):
        raise ValueError("physical_set requires a feasible seed with endpoint shape")

    # Reuse the SAKE-DT Jacobian pipeline and apply precisely the same W to
    # both prediction vectors and derivatives. Diagonal weights scale rows.
    target, j0 = observable_jacobian(observable, q0, jacobian_fn=jacobian_fn)
    target = target.copy()
    shape = target.shape
    complex_target = np.iscomplexobj(target)

    def apply(v):
        result = apply_residual_weights(v, weights=weights, observation_shape=shape)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite weighted observable or Jacobian")
        return result

    def pack(v):
        v = np.asarray(v)
        if v.shape != shape or np.iscomplexobj(v) != complex_target:
            raise ValueError("observable shape/dtype representation changed")
        return apply(real_observation(v))

    reference = pack(target)

    def weighted_jac(j):
        if j.shape != (reference.size, q0.size):
            raise ValueError("Jacobian does not match real residual representation")
        return apply(j)

    j = weighted_jac(j0)
    g = j.T @ j
    if not np.isfinite(g).all():
        raise ValueError("nonfinite information metric; check weights and units")
    s = np.linalg.svd(j, compute_uv=False)
    threshold = float(rank_rtol * s[0]) if s.size else 0.
    rank = int(np.count_nonzero(s > threshold))
    data = None if observed is None else pack(observed)
    base = None if data is None else float(np.linalg.norm(reference-data)**2)

    def point(q, message):
        prediction = pack(observable(q))
        d = q-q0
        residual_sq = None if data is None else float(np.linalg.norm(prediction-data)**2)
        return ProjectionPoint(q.copy(), float(np.linalg.norm(prediction-reference)**2),
            float(np.linalg.norm(j@d)**2), residual_sq,
            None if base is None else residual_sq-base,
            physical_set.is_physical(q, feasibility_tol), message)

    original = point(q0, "unmodified inversion endpoint")
    if original.physical:
        return GRIPResult(original, original, original if nonlinear else None,
                          g, s, rank, threshold, "already_physical")

    constraints = []
    if physical_set.margins is not None:
        constraint = {"type": "ineq", "fun": physical_set.margins}
        if physical_set.margin_jacobian is not None:
            constraint["jac"] = physical_set.margin_jacobian
        constraints.append(constraint)

    def solve(fun, start, label):
        # Constant objective scaling for numerical conditioning only.
        value, _ = fun(start)
        if value == 0. and physical_set.is_physical(start, feasibility_tol):
            return start.copy(), "zero objective at feasible start"
        scale = max(float(value), np.finfo(float).tiny)
        def scaled(q):
            v, grad = fun(q)
            return v/scale, grad/scale
        result = minimize(scaled, start, method="SLSQP", jac=True,
                          bounds=physical_set.bounds, constraints=constraints,
                          options={"maxiter": maxiter, "ftol": ftol})
        if not result.success or not physical_set.is_physical(result.x, feasibility_tol):
            raise RuntimeError(f"GRIP {label} failed: {result.message}; q={result.x}")
        return result.x, str(result.message)

    # Feasible Euclidean warm start only, not a covariance Frobenius claim.
    def euclidean(q):
        d = q-q0
        return float(d@d), 2*d
    warm, _ = solve(euclidean, seed, "feasible warm start")

    def quadratic(q):
        d = q-q0
        u = j@d
        return float(u@u), 2*j.T@u

    ql, msg = solve(quadratic, warm, "local projection")
    local = point(ql, msg)
    refined = None
    if nonlinear:
        def objective(q):
            prediction, derivative = observable_jacobian(observable, q, jacobian_fn=jacobian_fn)
            r = pack(prediction)-reference
            return float(r@r), 2*weighted_jac(derivative).T@r
        qn, msg = solve(objective, ql, "nonlinear projection")
        refined = point(qn, msg)
        # The feasible local point is also a candidate for the nonlinear
        # objective. Reject a material regression rather than hide it.
        if refined.prediction_distance_squared > local.prediction_distance_squared * (1+1e-8):
            raise RuntimeError("GRIP nonlinear objective increased from its feasible start")
    return GRIPResult(original, local, refined, g, s, rank, threshold, "projected")


__all__ = ["PhysicalSet", "ProjectionPoint", "GRIPResult", "correlation_matrix3",
           "correlation3_set", "project_endpoint"]
