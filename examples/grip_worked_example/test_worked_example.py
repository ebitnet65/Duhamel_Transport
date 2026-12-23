"""Regression and independent checks for the bundled synthetic example."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from grip_worked_example import (HERE, Problem, correlation_matrix, det_constraint,
                                  generate_data, physical)


class TestWorkedExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Problem(HERE/"synthetic_spectra.csv", HERE/"synthetic_metadata.json")
        cls.fit = cls.p.fit().x
        cls.repair = cls.p.repair(cls.fit)
        cls.summary = cls.p.summarize(cls.fit, {"fit":cls.fit, **cls.repair})

    def test_dataset_regeneration(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"data.csv",Path(d)/"metadata.json"
            generate_data(a,b)
            # Numerical rather than byte identity across possible BLAS/NumPy versions.
            p=Problem(a,b)
            np.testing.assert_allclose(p.y,self.p.y,rtol=1e-14,atol=1e-15)

    def test_fit_and_psd(self):
        self.assertFalse(physical(self.fit))
        self.assertLess(np.linalg.eigvalsh(correlation_matrix(self.fit))[0], -.01)
        for x in self.repair.values():
            self.assertTrue(physical(x))
            self.assertGreaterEqual(det_constraint(x), -1e-9)

    def test_physical_identity(self):
        x=np.array([.2,.3,.1])
        for y in self.p.repair(x).values():
            np.testing.assert_array_equal(x,y)

    def test_metric_and_repair(self):
        self.assertLess(self.summary["jacobian_central_difference_relative_error"],1e-6)
        self.assertGreater(self.summary["metric_eigenvalues"][0],0)
        r=self.summary["candidates"]
        self.assertGreater(r["frobenius"]["delta_chi_squared_data"],70.)
        self.assertLess(r["nonlinear_grip"]["weighted_prediction_distance_squared"],.025)
        self.assertLess(r["local_grip"]["weighted_prediction_distance_squared"],.025)
        self.assertLess(r["nonlinear_grip"]["delta_chi_squared_data"],.025)

    def test_constrained_fit_is_not_projection(self):
        xn=self.repair["nonlinear_grip"]
        xc=self.p.constrained_data_fit(self.fit,xn)
        self.assertTrue(physical(xc))
        self.assertLessEqual(self.p.residual(xc)@self.p.residual(xc),
                             self.p.residual(xn)@self.p.residual(xn)+1e-8)
        self.assertGreater(np.linalg.norm(xc-xn),1e-7)

if __name__=="__main__": unittest.main()
