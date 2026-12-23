#!/usr/bin/env python3
"""A data-to-physical-generator GRIP tutorial (NumPy/SciPy/Matplotlib).

The data are synthetic complex spectra of three resolved damped coherence
readouts. This deliberately minimal forward model illustrates the inversion
procedure, not a quantitative simulation of a particular DQC experiment.
Run with no arguments to read the bundled CSV and metadata; see README.md.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize

HERE = Path(__file__).resolve().parent
CHANNELS = ("13", "1f", "3f")
SEED = 20261223


def correlation_matrix(x):
    """Order: excited electronic states 1, 3, f; ground reference = 0."""
    a, b, c = x
    return np.array([[1., a, b], [a, 1., c], [b, c, 1.]])


def det_constraint(x):
    a, b, c = x
    return 1. + 2.*a*b*c - a*a - b*b - c*c


def det_jacobian(x):
    a, b, c = x
    return 2.*np.array([b*c-a, a*c-b, a*b-c])


def physical(x, tol=1e-9):
    return np.linalg.eigvalsh(correlation_matrix(x))[0] >= -tol


def forward(x, detuning, amplitude, variance):
    """S_k = integral_0^infty A_k exp[-gamma_k t + i Delta_k t] dt.

    detuning = angular frequency relative to each known resonance, ps^-1.
    Equal fixed gap variances C_ii = variance give gamma_k=variance*(1-x_k).
    All arrays have one row per readout.
    """
    gamma = variance * (1. - np.asarray(x))
    return amplitude[:, None] / (gamma[:, None] - 1j*detuning)


def jacobian(x, detuning, amplitude, variance):
    """Analytic derivative of the complex spectrum with respect to x."""
    gamma = variance * (1. - np.asarray(x))
    deriv = variance*amplitude[:, None] / (gamma[:, None] - 1j*detuning)**2
    jac = np.zeros(detuning.shape + (3,), dtype=complex)
    for k in range(3):
        jac[k, :, k] = deriv[k]
    return jac


def generate_data(data_path, metadata_path):
    """Write the fully specified, fixed-seed synthetic dataset."""
    variance = 40.
    amplitude = np.array([2.4, 30., .45])
    sigma = .012  # standard deviation of each real OR imaginary datum
    a, b = .82, .62
    c = a*b - np.sqrt((1.-a*a)*(1.-b*b))  # rank-two physical truth
    truth = np.array([a, b, c])
    detuning = np.broadcast_to(np.linspace(-100., 100., 101), (3, 101))
    rng = np.random.default_rng(SEED)
    noiseless = forward(truth, detuning, amplitude, variance)
    measured = noiseless + sigma*(rng.standard_normal(noiseless.shape)
                                  + 1j*rng.standard_normal(noiseless.shape))
    data_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with data_path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["channel", "detuning_ps_inv", "real", "imag",
                         "sigma_real", "sigma_imag"])
        for k, name in enumerate(CHANNELS):
            for w, z in zip(detuning[k], measured[k]):
                writer.writerow([name, f"{w:.17g}", f"{z.real:.17g}",
                                 f"{z.imag:.17g}", sigma, sigma])
    meta = {
        "description": "Fully synthetic complex coherence spectra; no experimental data.",
        "coordinate_order": list(CHANNELS),
        "detuning_unit": "angular frequency in ps^-1 relative to each resonance",
        "ground_referenced_variance_ps_inv": variance,
        "known_amplitudes": amplitude.tolist(),
        "noise": "Independent Gaussian real and imaginary quadratures; standard deviations in CSV.",
        "parameter_bounds": [-.99, .99],
        "generation_only_not_used_in_fit": {
            "seed": SEED, "truth": truth.tolist(),
            "design": "Rank-two physical truth on the PSD boundary deliberately illustrates finite-noise violations."
        }
    }
    metadata_path.write_text(json.dumps(meta, indent=2)+"\n")


def read_data(data_path, metadata_path):
    """Load CSV quadratures and independently specified model inputs."""
    meta = json.loads(metadata_path.read_text())
    if tuple(meta["coordinate_order"]) != CHANNELS:
        raise ValueError(f"Expected channels {CHANNELS}")
    groups = {c: [] for c in CHANNELS}
    with data_path.open(newline="") as f:
        for row in csv.DictReader(f):
            groups[row["channel"]].append([float(row[key]) for key in
                ("detuning_ps_inv", "real", "imag", "sigma_real", "sigma_imag")])
    if not groups[CHANNELS[0]] or len({len(v) for v in groups.values()}) != 1:
        raise ValueError("The tutorial expects three nonempty equally sampled channels.")
    m = np.array([sorted(groups[c], key=lambda z:z[0]) for c in CHANNELS])
    if not np.isfinite(m).all() or np.any(m[..., 3:] <= 0):
        raise ValueError("All data must be finite and uncertainties positive.")
    amp = np.asarray(meta["known_amplitudes"], dtype=float)
    variance = float(meta["ground_referenced_variance_ps_inv"])
    bounds = np.asarray(meta["parameter_bounds"], dtype=float)
    if (amp.shape != (3,) or not np.isfinite(amp).all() or not np.isfinite(variance)
        or variance <= 0 or bounds.shape != (2,) or not -1 <= bounds[0] < bounds[1] < 1):
        raise ValueError("Invalid forward-model or parameter metadata.")
    return m[..., 0], m[..., 1]+1j*m[..., 2], m[..., 3], m[..., 4], amp, variance, tuple(bounds)


class Problem:
    """A single data-to-generator inverse problem with diagonal whitening."""

    def __init__(self, data_path, metadata_path):
        self.w, self.y, self.sr, self.si, self.amp, self.var, self.bounds = read_data(data_path, metadata_path)

    def predict(self, x):
        return forward(x, self.w, self.amp, self.var)

    def whiten(self, z):
        return np.concatenate([(z.real/self.sr).ravel(), (z.imag/self.si).ravel()])

    def residual(self, x):
        return self.whiten(self.predict(x)-self.y)

    def jac(self, x):
        j = jacobian(x, self.w, self.amp, self.var)
        return np.vstack([(j.real/self.sr[..., None]).reshape(-1, 3),
                          (j.imag/self.si[..., None]).reshape(-1, 3)])

    def metric(self, x):
        j = self.jac(x)
        return j.T @ j

    def fit(self):
        # Constrain individual correlations only, not their collective PSD property.
        start = np.clip(np.array([.5, .5, .1]), *self.bounds)
        result = least_squares(self.residual, start, jac=self.jac,
                               bounds=self.bounds, ftol=1e-12, xtol=1e-12, gtol=1e-12)
        if not result.success:
            raise RuntimeError(result.message)
        return result

    def solve_physical(self, objective, gradient, start):
        result = minimize(objective, start, jac=gradient, method="SLSQP",
                          bounds=[self.bounds]*3,
                          constraints=[{"type":"ineq", "fun":det_constraint, "jac":det_jacobian}],
                          options={"ftol":1e-12, "maxiter":1000})
        if not result.success or not physical(result.x):
            raise RuntimeError(f"Constrained optimization failed: {result.message}, {result.x}")
        return result

    def repair(self, xhat):
        """All three projections target the same fitted model, not the noisy data."""
        G = self.metric(xhat)
        d = lambda x: x-xhat
        pred = self.predict(xhat)
        p = lambda x: self.whiten(self.predict(x)-pred)
        if physical(xhat):
            # No physical correction is needed; avoid demanding uniqueness.
            return dict(frobenius=xhat.copy(), local_grip=xhat.copy(),
                        nonlinear_grip=xhat.copy())
        # On this fixed equal-diagonal family, minimizing ||x-xhat||^2 is
        # equivalent to squared Frobenius covariance distance (factor 2*var^2).
        zero = np.zeros(3)
        if not self.bounds[0] <= 0 <= self.bounds[1]:
            raise ValueError("Tutorial projection requires zero inside the specified bounds.")
        xe = self.solve_physical(lambda x:d(x)@d(x), lambda x:2*d(x), zero).x
        xl = self.solve_physical(lambda x:d(x)@G@d(x), lambda x:2*G@d(x), xe).x
        xn = self.solve_physical(lambda x:p(x)@p(x), lambda x:2*self.jac(x).T@p(x), xl).x
        return dict(frobenius=xe, local_grip=xl, nonlinear_grip=xn)

    def constrained_data_fit(self, xhat, start):
        """Optional comparison: minimize chi-square to DATA, not fitted predictions."""
        base = self.residual(xhat) @ self.residual(xhat)
        return self.solve_physical(
            lambda x:self.residual(x)@self.residual(x)-base,
            lambda x:2*self.jac(x).T@self.residual(x), start).x

    def summarize(self, xhat, candidates):
        G = self.metric(xhat)
        evals, evecs = np.linalg.eigh(G)
        base = float(self.residual(xhat) @ self.residual(xhat))
        results = {}
        for label,x in candidates.items():
            dx = x-xhat
            delta = self.whiten(self.predict(x)-self.predict(xhat))
            res = self.residual(x)
            chi2 = float(res@res)
            results[label] = {
                "correlations": x.tolist(), "covariance_ps_inv": (self.var*correlation_matrix(x)).tolist(),
                "min_correlation_eigenvalue": float(np.linalg.eigvalsh(correlation_matrix(x))[0]),
                "coherence_linewidths_ps_inv": (self.var*(1.-x)).tolist(),
                "chi_squared_data": chi2, "delta_chi_squared_data": chi2-base,
                "weighted_prediction_distance_squared": float(delta@delta),
                "local_quadratic_prediction_distance_squared": float(dx@G@dx)
            }
        # Validate analytic derivatives with central differences of WHITENED response.
        h = 1e-5
        fds = np.column_stack([(self.whiten(self.predict(xhat+h*e))-
                               self.whiten(self.predict(xhat-h*e)))/(2*h) for e in np.eye(3)])
        error = float(np.linalg.norm(self.jac(xhat)-fds)/np.linalg.norm(fds))
        # Per-column checks avoid hiding discrepancies in the weak direction.
        column_error = np.linalg.norm(self.jac(xhat)-fds,axis=0)/np.linalg.norm(fds,axis=0)
        if error > 1e-6 or np.max(column_error) > 1e-6:
            raise RuntimeError(f"Jacobian check failed: {error}")
        return {
            "data_points_complex": int(self.y.size),
            "data_points_real": int(2*self.y.size),
            "unconstrained_fit_parameter_count": 3,
            "unconstrained_reduced_chi_squared": base/(2*self.y.size-3),
            "metric": G.tolist(), "metric_eigenvalues": evals.tolist(),
            "metric_eigenvectors_columns": evecs.tolist(),
            "metric_condition_number": float(evals[-1]/evals[0]),
            "jacobian_central_difference_relative_error": error,
            "jacobian_column_relative_errors": column_error.tolist(),
            "fit_coordinates": list(CHANNELS), "candidates": results,
            "note": "Whitened real/imaginary quadratures with known synthetic noise; the PSD boundary requires nonstandard statistical inference."
        }


def plot_results(p, candidates, out):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    fig, axs = plt.subplots(2,3,figsize=(10.8,5.6),layout="constrained",
                            gridspec_kw={"height_ratios":[1.3,1]})
    colors = {"fit":"#29333D", "frobenius":"#B84A00", "nonlinear_grip":"#19805D"}
    names = {"fit":"Unconstrained fit", "frobenius":"Frobenius repair", "nonlinear_grip":"Nonlinear GRIP"}
    preds = {k:p.predict(candidates[k]) for k in colors}
    ref=preds["fit"]
    for k, channel in enumerate(CHANNELS):
        ax=axs[0,k]
        ax.scatter(p.w[k],p.y[k].real,s=12,color="#8593A0",alpha=.65,edgecolor="none",label="Synthetic data")
        for key in colors:
            ax.plot(p.w[k],preds[key][k].real,color=colors[key],label=names[key],
                    linewidth=1.6,linestyle={"fit":"-","frobenius":"--","nonlinear_grip":":"}[key])
        ax.set_title(f"({chr(97+k)})  {channel} coherence")
        ax.set_xlabel(r"Detuning (ps$^{-1}$)")
        if k==0: ax.set_ylabel(r"$\mathrm{Re}\,S$ (arb. units)")
        ax=axs[1,k]
        ax.axhspan(-1.,1.,color="#E5E9EC",zorder=0,label=r"$\pm1\sigma$")
        ax.axhline(0,color="#697680",lw=.8)
        for key in ("frobenius","nonlinear_grip"):
            ax.plot(p.w[k],(preds[key][k]-ref[k]).real/p.sr[k],color=colors[key],
                    linewidth=1.8,linestyle="--" if key=="frobenius" else "-")
        ax.set_title(f"({chr(100+k)})  Change from fitted spectrum")
        ax.set_ylim(-2.8,2.8)
        ax.set_xlabel(r"Detuning (ps$^{-1}$)")
        if k==0: ax.set_ylabel(r"$\Delta\mathrm{Re}\,S/\sigma$")
    handles, labels = axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=4,frameon=False)
    fig.savefig(out/"grip_worked_example.pdf")
    fig.savefig(out/"grip_worked_example.png",dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=HERE/"synthetic_spectra.csv")
    ap.add_argument("--metadata",type=Path,default=HERE/"synthetic_metadata.json")
    ap.add_argument("--out",type=Path,default=HERE/"outputs")
    ap.add_argument("--generate-only",action="store_true",help="Explicitly write synthetic CSV and metadata, then exit.")
    args=ap.parse_args()
    if args.generate_only:
        generate_data(args.data,args.metadata)
        return
    p=Problem(args.data,args.metadata)
    fit=p.fit()
    candidates={"fit":fit.x,**p.repair(fit.x)}
    candidates["constrained_data_fit"]=p.constrained_data_fit(fit.x,candidates["nonlinear_grip"])
    summary=p.summarize(fit.x,candidates)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    np.savez_compressed(args.out/"predictions.npz",detuning=p.w,data=p.y,
                        sigma_real=p.sr,sigma_imag=p.si,**{k:p.predict(x) for k,x in candidates.items()})
    import matplotlib
    matplotlib.use("Agg")
    plot_results(p,candidates,args.out)
    print(f"Unconstrained reduced chi-square: {summary['unconstrained_reduced_chi_squared']:.4f}")
    for label,v in summary["candidates"].items():
        print(f"{label:24s} {np.array(v['correlations'])}  "
              f"lambda_min={v['min_correlation_eigenvalue']:+.5g}  "
              f"D^2={v['weighted_prediction_distance_squared']:.6g}  "
              f"delta chi^2={v['delta_chi_squared_data']:.6g}")
    print(f"Jacobian relative error: {summary['jacobian_central_difference_relative_error']:.3g}")


if __name__=="__main__":
    main()
