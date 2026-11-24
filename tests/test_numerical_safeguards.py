"""Run with the project's SciPy/Torch environment; no data files are required.

On this Windows environment, set MKL_THREADING_LAYER=SEQUENTIAL and
OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=2 before launching Python.
This avoids duplicate Intel OpenMP runtimes without permitting duplicate runtimes.

These are solver/lifecycle checks, not substitutes for the real-data diagnostics.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch  # Import the project's Torch runtime before NumPy/MKL on Windows.
import numpy as np
from scipy import sparse

from rlprm.core.LinearSolveManager import LinearSolveManager, SolveConfig
from rlprm.core.rlpr_layout_optimizer import (
    EvalConfig, LayoutConfig, RLPRLayoutOptimizer, _validated_nonnegative,
)


class NumericalSafeguardsTests(unittest.TestCase):
    @staticmethod
    def reference_2x2(A, B):
        # Explicit independent 2x2 reference avoids an additional dense LAPACK runtime.
        a, b, c, d = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
        return np.stack((d * B[0] - b * B[1], -c * B[0] + a * B[1])) / (a * d - b * c)

    def manager(self, **kwargs):
        return LinearSolveManager(SolveConfig(**kwargs))

    def solve(self, manager, A, B, key="test"):
        return manager.solve_batched(A_key=key, A_builder=lambda: sparse.csc_matrix(A), B=B)

    def test_finite_normal_all_direct_paths_and_cache(self):
        A = np.array([[1.0, -0.2], [-0.3, 1.0]])
        B = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])
        for factorization in (True, False):
            for batched in (True, False):
                with self.subTest(factorization=factorization, batched=batched):
                    manager = self.manager(use_factorization=factorization, use_batched_rhs=batched, rhs_chunk_size=2)
                    for _ in range(2):
                        X = self.solve(manager, A, B)
                        np.testing.assert_allclose(X, self.reference_2x2(A, B), rtol=1e-13, atol=1e-13)
                    self.assertLessEqual(manager.stats.max_scaled_residual, 1e-10)
                    self.assertEqual(manager.stats.fallback_count, 0)
                    if factorization:
                        self.assertEqual(manager.stats.cache_hit, 1)

    def test_near_singular_valid_residual_not_arbitrary_regularization(self):
        # rho(Q) = 1 - 1e-12; large flow is valid and is not replaced by zero.
        A = np.diag([1.0, 1e-12])
        B = np.array([1.0, 1.0])
        manager = self.manager()
        X = self.solve(manager, A, B)
        np.testing.assert_allclose(X, [1.0, 1e12], rtol=1e-14)
        self.assertLessEqual(manager.stats.max_scaled_residual, 1e-10)

    def test_singular_inconsistent_system_raises(self):
        for factorization in (True, False):
            with self.subTest(factorization=factorization):
                with self.assertRaisesRegex(np.linalg.LinAlgError, "Direct and iterative solves failed"):
                    self.solve(self.manager(use_factorization=factorization), [[1.0, 0.0], [0.0, 0.0]], [1.0, 1.0])

    def test_lu_failure_uses_verified_gmres_per_rhs(self):
        manager = self.manager()
        A = np.array([[2.0, -0.1], [-0.1, 1.0]])
        B = np.eye(2)
        with patch("scipy.sparse.linalg.splu", side_effect=RuntimeError("injected LU failure")):
            X = self.solve(manager, A, B)
        np.testing.assert_allclose(X, self.reference_2x2(A, B), atol=1e-12)
        self.assertEqual(manager.stats.fallback_count, 1)

    def test_disabled_fallback_is_respected(self):
        with patch("scipy.sparse.linalg.splu", side_effect=RuntimeError("injected LU failure")):
            with self.assertRaisesRegex(np.linalg.LinAlgError, "Direct solve failed"):
                self.solve(self.manager(iterative_fallback=False), np.eye(2), np.ones(2))

    def test_cached_lu_bad_finite_and_nonfinite_solutions_rejected(self):
        for bad in (np.zeros((2, 1)), np.full((2, 1), np.nan)):
            with self.subTest(bad=repr(bad)):
                manager = self.manager(iterative_fallback=False)
                manager._fact_cache[("test", "scipy")] = SimpleNamespace(solve=lambda rhs: bad)
                with self.assertRaises(np.linalg.LinAlgError):
                    self.solve(manager, np.diag([1.0, 1e-12]), np.ones(2))
                self.assertNotIn(("test", "scipy"), manager._fact_cache)

    def test_bad_lu_solution_recovers_only_through_verified_fallback(self):
        manager = self.manager()
        manager._fact_cache[("test", "scipy")] = SimpleNamespace(solve=lambda rhs: np.zeros_like(rhs))
        np.testing.assert_allclose(self.solve(manager, np.eye(2), np.ones(2)), np.ones(2))
        self.assertEqual(manager.stats.fallback_count, 1)

    def test_gmres_info_and_residual_checked_independently(self):
        def nonconverged(A, b, *, rtol, atol, maxiter):
            return np.ones_like(b), 1

        def incorrect_success(A, b, *, rtol, atol, maxiter):
            return np.zeros_like(b), 0

        for gmres in (nonconverged, incorrect_success):
            with self.subTest(gmres=gmres.__name__):
                with patch("scipy.sparse.linalg.splu", side_effect=RuntimeError("injected")), patch("scipy.sparse.linalg.gmres", new=gmres):
                    with self.assertRaises(np.linalg.LinAlgError):
                        self.solve(self.manager(), np.eye(2), np.ones(2))

    def test_legacy_gmres_tol_interface(self):
        def legacy(A, b, *, tol, atol, maxiter):
            self.assertEqual(tol, 1e-12)
            return self.reference_2x2(A.toarray(), b), 0

        with patch("scipy.sparse.linalg.splu", side_effect=RuntimeError("injected")), patch("scipy.sparse.linalg.gmres", new=legacy):
            np.testing.assert_allclose(self.solve(self.manager(), np.eye(2), np.ones(2)), np.ones(2))

    def test_nonfinite_input_rejected_before_fallback(self):
        for A, B in (([[np.nan]], [1.0]), ([[1.0]], [np.inf])):
            manager = self.manager()
            with self.assertRaisesRegex(np.linalg.LinAlgError, "nonfinite coefficients or RHS"):
                self.solve(manager, A, B)
            self.assertEqual(manager.stats.fallback_count, 0)

    def test_empty_linear_system_is_legal(self):
        result = self.solve(self.manager(), sparse.csc_matrix((0, 0)), np.zeros(0))
        self.assertEqual(result.shape, (0,))

    def test_nonnegative_roundoff_only(self):
        np.testing.assert_array_equal(_validated_nonnegative([-1e-12, 0, 2], context="test"), [0, 0, 2])
        for value in ([-1e-4], [np.nan], [np.inf]):
            with self.assertRaises(np.linalg.LinAlgError):
                _validated_nonnegative(value, context="test")

    def optimizer(self):
        model = SimpleNamespace(graph=SimpleNamespace(links=[0, 1, 2]))
        optimizer = RLPRLayoutOptimizer(model, [(0, 2)])
        optimizer._static_cache[2] = {"Pn": np.zeros((4, 4)), "A_prior": sparse.eye(3)}
        return optimizer

    def test_prior_failure_has_context_not_zero(self):
        optimizer = self.optimizer()
        rlpr = SimpleNamespace(manager=SimpleNamespace(solve=Mock(side_effect=np.linalg.LinAlgError("injected"))))
        with self.assertRaisesRegex(np.linalg.LinAlgError, r"Prior entropy solve failed for OD=\(0, 2\)"):
            optimizer._calc_prior_entropy(0, 2, cfg=EvalConfig(), rlpr=rlpr)

    def test_segment_z_y_failure_no_partial_cache(self):
        layout = LayoutConfig(detectors=[1], detection_rates={1: 0.8})
        for failing_stage in ("Z", "Y"):
            optimizer = self.optimizer()
            def solve_batched(**kwargs):
                if f"seg_{failing_stage}" in kwargs["A_key"][0]:
                    raise np.linalg.LinAlgError("injected")
                return np.zeros_like(kwargs["B"])
            manager = self.manager()
            manager.solve_batched = solve_batched
            rlpr = SimpleNamespace(manager=manager)
            with self.assertRaisesRegex(np.linalg.LinAlgError, f"Segment {failing_stage} solve failed for destination=2"):
                optimizer._precompute_segment_info(rlpr, layout, EvalConfig())
            self.assertIsNone(optimizer._segment_cache)

    def test_skeleton_failure_not_initial_flow(self):
        optimizer = self.optimizer()
        optimizer._segment_cache = {(2, 1): {"z": np.array([0.4, 1.0, 0.0]), "h": np.ones(3)}}
        rlpr = SimpleNamespace(manager=self.manager())
        layout = LayoutConfig(detectors=[1], detection_rates={1: 0.8})
        with self.assertRaisesRegex(np.linalg.LinAlgError, "Skeleton flow solve failed for OD="):
            optimizer._calc_analytical_path_entropy(rlpr, layout, {(0, 2): 1.0})

    def test_empty_skeleton_is_legitimate_and_no_solve_needed(self):
        optimizer = self.optimizer()
        optimizer._segment_cache = {(2, 2): {"z": np.array([1.0, 1.0, 0.0]), "h": np.array([2.0, 1.0, 0.0])}}
        manager = Mock()
        result = optimizer._calc_analytical_path_entropy(SimpleNamespace(manager=manager), LayoutConfig([], {}), {(0, 2): 1.0})
        self.assertEqual(result, 2.0)
        manager.solve.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
