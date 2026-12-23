"""Regression tests for the shared response-geometry / GRIP interface."""
from __future__ import annotations
import importlib.util
import unittest
import numpy as np

from sake_dt.grip import PhysicalSet, correlation3_set, correlation_matrix3, project_endpoint
from spectral_observability import information_metric, real_observation, apply_residual_weights
from dimer_endpoint_inversion import EndpointRecoveryResult, grip_dimer_endpoint
from examples.grip_worked_example.run_sake_dt_grip import run


class TestGRIP(unittest.TestCase):
    def test_complex_weighting_and_full_whitener(self):
        a = np.array([[1+1j, .3-2j, 5.], [2-3j, 1., -1j]])
        w = np.array([[2., .1, .2, 0.], [0., .5, .1, 0.],
                      [.1, 0., 1., .1], [0., .1, 0., 2.]])
        q0 = np.array([.8, .8, -.2])
        result = project_endpoint(lambda x:a@x, q0, correlation3_set(),
                                  jacobian_fn=lambda _:a, weights=w,
                                  observed=a@q0 + .1+.2j)
        self.assertFalse(result.original.physical)
        self.assertTrue(result.selected.physical)
        np.testing.assert_allclose(result.metric, information_metric(a, weights=w))
        np.testing.assert_allclose(result.local.parameters, result.selected.parameters,
                                   rtol=1e-7, atol=1e-7)
        r = w@real_observation(a@(result.endpoint-q0))
        self.assertAlmostEqual(result.selected.prediction_distance_squared, float(r@r))
        self.assertAlmostEqual(result.selected.local_distance_squared, float(r@r))

    def test_already_physical_identity_and_input_not_mutated(self):
        q0 = np.array([.1, -.2, .3])
        original = q0.copy()
        result = project_endpoint(lambda x:x, q0, correlation3_set(),
                                  jacobian_fn=lambda _:np.eye(3))
        self.assertEqual(result.status, "already_physical")
        np.testing.assert_array_equal(result.endpoint, original)
        result.endpoint[:] = 5
        np.testing.assert_array_equal(q0, original)
        np.testing.assert_array_equal(result.endpoint, original)
        self.assertEqual(result.selected.prediction_distance_squared, 0.)

    def test_dark_direction_no_ridge(self):
        # A correction entirely in the invisible coordinate restores PSD.
        q0 = np.array([.8, .8, -.1])
        a = np.array([[1., 0., 0.], [0., 1., 0.]])
        result = project_endpoint(lambda x:a@x, q0, correlation3_set(),
                                  jacobian_fn=lambda _:a, nonlinear=False)
        self.assertEqual(result.rank, 2)
        self.assertIsNone(result.nonlinear)
        self.assertGreaterEqual(np.linalg.eigvalsh(correlation_matrix3(result.endpoint))[0], -1e-9)
        np.testing.assert_allclose(result.metric, np.diag([1., 1., 0.]))
        np.testing.assert_allclose(result.endpoint[:2], q0[:2], atol=1e-7)
        self.assertLess(result.selected.prediction_distance_squared, 1e-13)

    def test_rank_zero(self):
        result = project_endpoint(lambda x:np.zeros(1), np.array([.8,.8,-.1]),
                                  correlation3_set(), jacobian_fn=lambda x:np.zeros((1,3)))
        self.assertTrue(result.selected.physical)
        self.assertEqual(result.rank, 0)
        self.assertEqual(result.selected.prediction_distance_squared, 0.)

    def test_bad_seed_and_mismatched_jacobian(self):
        with self.assertRaises(ValueError):
            project_endpoint(lambda x:x, np.array([0.]), PhysicalSet(
                seed=np.array([-1.]), bounds=((0., None),)), jacobian_fn=lambda x:np.eye(1))
        with self.assertRaises(ValueError):
            project_endpoint(lambda x:x+0j, np.array([.1,.2,.3]), correlation3_set(),
                             jacobian_fn=lambda x:np.eye(3))

    def test_reject_solver_failure(self):
        with self.assertRaises(RuntimeError):
            project_endpoint(lambda x:x, np.array([.8,.8,-.2]), correlation3_set(),
                             jacobian_fn=lambda x:np.eye(3), maxiter=1)

    def test_weights_match_explicit_operator_without_dense_diagonal(self):
        values = np.arange(12.).reshape(4,3)
        diag = np.array([2., .5])
        expected = np.diag(np.tile(diag, 2))@values
        np.testing.assert_array_equal(
            apply_residual_weights(values, weights=diag, observation_shape=(2,)), expected)
        np.testing.assert_array_equal(
            apply_residual_weights(values[:,0], weights=diag, observation_shape=(2,)), expected[:,0])
        np.testing.assert_array_equal(
            apply_residual_weights(values, weights=2., observation_shape=(2,)), 2*values)
        # An identity weight with this size must not allocate an n^2 array.
        big = np.ones((50000,3))
        np.testing.assert_array_equal(
            apply_residual_weights(big, weights=None, observation_shape=(50000,)), big)

    def test_worked_data_regression(self):
        result = run()
        self.assertEqual(result.status, "projected")
        self.assertEqual(result.rank, 3)
        self.assertFalse(result.original.physical)
        self.assertTrue(result.local.physical)
        self.assertTrue(result.selected.physical)
        self.assertAlmostEqual(result.original.data_residual_squared, 595.7198089, places=5)
        self.assertAlmostEqual(result.selected.delta_data_residual_squared, .015583, places=5)
        self.assertLessEqual(result.selected.prediction_distance_squared,
                             result.local.prediction_distance_squared)
        np.testing.assert_allclose(result.endpoint, [.81815033,.61963377,.05563777], atol=1e-6)

    def test_endpoint_adapter_preserves_fit_and_weights(self):
        q = np.array([.02,.01,.03])
        obs = np.array([.1,.02,.05])
        result = EndpointRecoveryResult(
            q, q.copy(), True, "mock analytic observable", 0., 0.,
            None, None, 0., 1, 1, np.ones(3), 1., 3, ())
        grip = grip_dimer_endpoint(lambda x,t: t*x, obs, 2., result,
                                  jacobian_fn=lambda x: 2.*np.eye(3))
        self.assertEqual(grip.status, "already_physical")
        np.testing.assert_array_equal(grip.endpoint, q)
        self.assertAlmostEqual(grip.original.data_residual_squared,
                               np.linalg.norm(2*q-obs)**2/np.linalg.norm(obs)**2)
        np.testing.assert_allclose(grip.metric, 4*np.eye(3)/np.linalg.norm(obs)**2)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "JAX optional dependency")
    def test_real_jax_dimer_recovery_and_grip(self):
        from dimer_endpoint_inversion import recover_dimer_endpoint, EndpointRecoveryConfig
        from dimer_spectral_observable import DimerSpectrumConfig, build_packed_dimer_spectral_observable
        grid = np.linspace(.86, 1.32, 5)
        observable = build_packed_dimer_spectral_observable(DimerSpectrumConfig(grid, grid, eta=.03))
        y = np.asarray(observable(np.array([.025,.014,.022]), .8))
        recovery = recover_dimer_endpoint(
            observable, y, .8, config=EndpointRecoveryConfig(
                starts=((.04,.006,.012),(-.04,.025,.035)), n_random_starts=0))
        self.assertTrue(recovery.success)
        result = grip_dimer_endpoint(observable, y, .8, recovery)
        self.assertEqual(result.status, "already_physical")
        np.testing.assert_array_equal(result.endpoint, recovery.endpoint)
        self.assertAlmostEqual(result.original.data_residual_squared, 2*recovery.objective,
                               places=12)


if __name__ == "__main__":
    unittest.main()
