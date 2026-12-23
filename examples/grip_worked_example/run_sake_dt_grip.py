"""Run the archived synthetic data inversion through the package GRIP stage.

From the repository root:
python -m examples.grip_worked_example.run_sake_dt_grip
"""
from __future__ import annotations
import json
import numpy as np

from sake_dt.grip import correlation3_set, project_endpoint
from .grip_worked_example import HERE, Problem, jacobian


def run():
    problem = Problem(HERE/"synthetic_spectra.csv", HERE/"synthetic_metadata.json")
    fit = problem.fit()
    result = project_endpoint(
        problem.predict, fit.x, correlation3_set(problem.bounds),
        jacobian_fn=lambda x: jacobian(x, problem.w, problem.amp, problem.var),
        weights=np.concatenate((1/problem.sr.ravel(), 1/problem.si.ravel())),
        observed=problem.y,
    )
    return result


if __name__ == "__main__":
    print(json.dumps(run().to_dict(), indent=2, allow_nan=False))
