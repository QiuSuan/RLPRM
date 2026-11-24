"""The opt-in release promise: check real matrices, stop without repair."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from rlprm.core.LinearSolveManager import LinearSolveManager, SolveConfig
from rlprm.core.numerical_diagnostics import NumericalDiagnostics, NumericalCheckError, spectral_radius


class OptionalDiagnosticsTests(unittest.TestCase):
    def test_transient_cycle_and_actual_solution(self):
        q = np.array([[0, .4], [.5, 0]])
        a = np.eye(2) - q
        observer = NumericalDiagnostics()
        manager = LinearSolveManager(SolveConfig(numerical_diagnostics=observer))
        x = manager.solve(A_key=("h_base", 1), A_builder=lambda: a, b=np.ones(2))
        np.testing.assert_allclose(a @ x, np.ones(2))
        record = observer.report()["systems"][0]
        self.assertEqual(record["status"], "verified")
        self.assertAlmostEqual(record["rho"], np.sqrt(.2))
        self.assertLess(record["max_scaled_residual"], 1e-12)

    def test_closed_cycle_is_rejected_before_factorization(self):
        a = np.eye(2) - np.array([[0, 1.], [1., 0]])
        observer = NumericalDiagnostics()
        manager = LinearSolveManager(SolveConfig(numerical_diagnostics=observer))
        with self.assertRaises(NumericalCheckError):
            manager.solve(A_key=("h_base", 1), A_builder=lambda: a, b=np.ones(2))
        self.assertEqual(manager.stats.factor_count, 0)
        self.assertEqual(observer.report()["statuses"]["invalid"], 1)

    def test_changed_matrix_cannot_reuse_lu_under_same_solver_key(self):
        observer = NumericalDiagnostics()
        manager = LinearSolveManager(SolveConfig(numerical_diagnostics=observer))
        first, second = np.eye(2), np.diag([1., .5])
        # This RHS solves correctly under either factor: a residual-only check
        # would not reveal accidental reuse until a later RHS is encountered.
        for a in (first, second):
            manager.solve(A_key=("h_base", 1), A_builder=lambda: a, b=np.array([1., 0.]))
        self.assertEqual(manager.stats.factor_count, 2)
        x = manager.solve(A_key=("h_base", 1), A_builder=lambda: second, b=np.ones(2))
        np.testing.assert_array_equal(x, [1., 2.])
        self.assertEqual(manager.stats.fallback_count, 0)

    def test_near_singular_stops_despite_transience(self):
        observer = NumericalDiagnostics()
        with self.assertRaises(NumericalCheckError):
            observer.check(np.diag([1e-12, 1.]), ("h_base", 1))
        record = observer.report()["systems"][0]
        self.assertEqual(record["status"], "near_singular")
        self.assertLess(record["rho"], 1)
        self.assertLessEqual(record["rcond_inf"], 1e-10)

    def test_estimator_failure_is_unconfirmed_not_invalid(self):
        observer = NumericalDiagnostics()
        with patch("rlprm.core.numerical_diagnostics.spectral_radius", side_effect=RuntimeError("estimate failed")):
            with self.assertRaises(NumericalCheckError):
                observer.check(np.eye(2), ("h_base", 1))
        self.assertEqual(observer.report()["statuses"]["unconfirmed"], 1)
        self.assertEqual(observer.report()["statuses"]["invalid"], 0)

    def test_transpose_uses_actual_coefficient_norm(self):
        q = np.array([[0, .2, .4], [0, 0, .1], [0, 0, 0]])
        observer = NumericalDiagnostics()
        a = (np.eye(3) - q).T
        record = observer.check(a, ("prior", 1))
        self.assertEqual(record["coefficient"], "I-Q.T")
        self.assertAlmostEqual(record["coefficient_inf_norm"], 1.5)
        self.assertNotEqual(record["coefficient_inf_norm"], np.linalg.norm(a.T, np.inf))
        self.assertAlmostEqual(record["rcond_inf"], 1 / np.linalg.cond(a, np.inf))

    def test_cache_changes_with_coefficients_support_dtype_and_settings(self):
        observer = NumericalDiagnostics()
        observer.check(np.eye(2), ("h_base", 1))
        observer.check(np.eye(2), ("h_base", 1))
        self.assertEqual(observer.cache_hits, 1)
        observer.context = {"detectors": [1]}
        observer.check(np.eye(2), ("h_base", 1))
        observer.check(np.eye(2) * .9, ("h_base", 1))
        observer.check(np.eye(2, dtype=np.float32), ("h_base", 1))
        observer.rcond_threshold = 1e-9
        observer.check(np.eye(2), ("h_base", 1))
        self.assertEqual(observer.report()["unique_checks"], 5)

    def test_empty_support_is_not_a_verified_nonempty_system(self):
        observer = NumericalDiagnostics()
        observer.check(sparse.csc_matrix((0, 0)), ("h_base", 1))
        self.assertEqual(observer.report()["statuses"]["empty"], 1)
        self.assertEqual(observer.report()["statuses"]["verified"], 0)

    def test_sparse_scc_path(self):
        # A strongly connected, aperiodic nonnegative kernel has Perron root .6.
        n = 64
        q = .2 * sparse.eye(n) + .4 * sparse.csr_matrix((np.ones(n), (np.arange(n), (np.arange(n)+1) % n)), shape=(n,n))
        radius, details = spectral_radius(q)
        self.assertAlmostEqual(radius, .6, places=8)
        self.assertIn("scipy.sparse.linalg.eigs(which=LM)", details["methods"])

    def test_dense_condition_resource_limit_is_explicit(self):
        observer = NumericalDiagnostics(dense_limit=2)
        with self.assertRaises(NumericalCheckError):
            observer.check(np.eye(3), ("h_base", 1))
        self.assertEqual(observer.report()["statuses"]["unconfirmed"], 1)


if __name__ == "__main__":
    unittest.main()
