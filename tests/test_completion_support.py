"""Structural harmonic support and tiny legitimate event tests (no magnitude cutoff)."""
import os
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '2'
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
from scipy import sparse

from rlprm.core.RLPR_base import completion_support, mask_unreachable_completion
from rlprm.core.RLPR import RLPR
from rlprm.core.rlpr_layout_optimizer import RLPRLayoutOptimizer, LayoutConfig, EvalConfig, _xlogx


class CompletionSupportTests(unittest.TestCase):
    def fixture(self):
        P = np.zeros((6,6))
        # A reachable target with probability 1e-120 from origin 0.
        P[0,1], P[0,3] = 1e-60, 1.0
        P[1,2], P[1,3] = 1e-60, 1.0
        P[2,3] = P[4,3] = 1.0
        P[3,5] = P[5,5] = 1.0
        model = SimpleNamespace(graph=SimpleNamespace(links=list(range(5))),
                model=SimpleNamespace(layers=[SimpleNamespace(weight=torch.zeros(1,dtype=torch.float64))]),
                p={3: torch.tensor(P,dtype=torch.float64)})
        rlpr = RLPR(model, [2], detection_rate=1.0)
        optimizer = RLPRLayoutOptimizer(model, [(0,3)])
        optimizer._static_cache[3] = {'Pn': P, 'A_prior': sparse.csc_matrix(np.eye(5)-P[:5,:5].T)}
        return model, rlpr, optimizer

    def test_structural_zero_and_positive_tiny_support_are_distinct(self):
        K = np.array([[0,1e-60,0],[0,0,0],[0,0,.5]])
        B = np.array([0,1e-60,0.])
        noisy_H = np.array([1e-120,1e-60,1.7e-41])
        H, support = mask_unreachable_completion(K,B,noisy_H)
        np.testing.assert_array_equal(support,[True,True,False])
        self.assertEqual(H[2],0.)
        self.assertEqual(H[0],1e-120)
        self.assertEqual(H[1],1e-60)
        np.testing.assert_allclose((np.eye(3)-K)@H, B, rtol=1e-14, atol=0)

    def test_each_target_has_its_own_exact_graph_support(self):
        K = np.array([[0,.1,0],[0,0,0],[0,0,.5]])
        B = np.array([[0,0],[.1,0],[0,1e-100]])
        np.testing.assert_array_equal(completion_support(sparse.csc_matrix(K),B),
                    [[True,False],[True,False],[False,True]])

    def test_reachable_nonpositive_lu_is_recovered(self):
        H, _ = mask_unreachable_completion(np.zeros((1,1)),np.array([1e-300]),np.array([0.]))
        self.assertEqual(H[0],1e-300)

    def test_reachable_positive_but_wrong_tiny_lu_is_recovered(self):
        K = np.array([[0,1e-60],[0,0.]])
        B = np.array([0.,1e-60])
        H, support = mask_unreachable_completion(K,B,np.array([1e-41,1e-60]))
        np.testing.assert_array_equal(support,[True,True])
        np.testing.assert_allclose(H,[1e-120,1e-60],rtol=1e-14,atol=0)

    def test_unrepresentable_reachable_probability_fails_explicitly(self):
        K = np.array([[0,1e-200],[0,0.]])
        B = np.array([0.,1e-200])
        with self.assertRaisesRegex(np.linalg.LinAlgError,'underflowed'):
            mask_unreachable_completion(K,B,np.array([0.,1e-200]))

    def test_real_h_solver_and_sampler_keep_tiny_reachable_event(self):
        _, rlpr, _ = self.fixture()
        h,b = rlpr._calculate_h_and_b(3,2,True)
        self.assertAlmostEqual(float(h[0])/1e-120,1.,places=12)
        self.assertEqual(float(h[4]),0.)
        paths = rlpr.sample_segment_parallel(torch.tensor([0,0],dtype=torch.long),2,3,True,max_steps=4)
        self.assertEqual(paths,[[1,2],[1,2]])
        with self.assertRaisesRegex(ValueError,'unreachable segment'):
            rlpr.sample_segment_parallel(torch.tensor([4],dtype=torch.long),2,3,True)
        self.assertLessEqual(rlpr.manager.stats.max_scaled_residual,1e-10)
        self.assertEqual(rlpr.manager.stats.nonnegative_recovery_calls,0)

    def test_real_segment_Z_Y_keep_tiny_probability(self):
        _,rlpr,optimizer = self.fixture()
        optimizer._precompute_segment_info(rlpr,LayoutConfig([2],{2:1.}),EvalConfig())
        segment = optimizer._segment_cache[(3,2)]
        self.assertAlmostEqual(segment['z'][0]/1e-120,1.,places=12)
        self.assertEqual(segment['z'][4],0.)
        self.assertTrue(np.isfinite(segment['h']).all())
        self.assertAlmostEqual(segment['h'][0],0.,places=10)
        self.assertLessEqual(rlpr.manager.stats.max_scaled_residual,1e-10)

    def test_doob_segment_kernel_uses_no_tiny_probability_cutoff(self):
        _,rlpr,optimizer = self.fixture()
        kernel = optimizer._build_segment_kernel(rlpr=rlpr,d=3,target=2,target_is_observed=True,cfg=EvalConfig())
        A = kernel['A_builder']().toarray()
        # Expected-visit system is transposed: 0 continues deterministically to 1.
        self.assertEqual(A[1,0],-1.)
        self.assertEqual(kernel['rowH'][0],0.)

    def test_corrupted_tiny_positive_Y_recovers_actual_conditional_entropy(self):
        P=np.zeros((7,7))
        P[0,1],P[0,2],P[0,3]=1e-60,1e-120,1.
        P[1,2],P[1,3]=1e-60,1.
        P[2,3]=P[5,2]=P[3,6]=P[6,6]=1.
        P[4,2]=P[4,5]=.5
        model=SimpleNamespace(graph=SimpleNamespace(links=list(range(6))),
            model=SimpleNamespace(layers=[SimpleNamespace(weight=torch.zeros(1,dtype=torch.float64))]),
            p={3:torch.tensor(P,dtype=torch.float64)})
        rlpr=RLPR(model,[2],detection_rate=1.)
        optimizer=RLPRLayoutOptimizer(model,[(0,3)])
        optimizer._static_cache[3]={'Pn':P,'A_prior':sparse.csc_matrix(np.eye(6)-P[:6,:6].T)}
        original=rlpr.manager.solve_batched
        def corrupted(**kwargs):
            answer=np.asarray(original(**kwargs)).reshape(kwargs['B'].shape)
            if 'seg_Y' in kwargs['A_key'][0]:
                answer[0,0]=1e-41
            return answer
        rlpr.manager.solve_batched=corrupted
        optimizer._precompute_segment_info(rlpr,LayoutConfig([2],{2:1.}),EvalConfig())
        self.assertAlmostEqual(optimizer._segment_cache[(3,2)]['h'][0],np.log(2),places=12)
        self.assertEqual(rlpr.manager.stats.nonnegative_recovery_calls,1)
        self.assertEqual(rlpr.manager.stats.nonnegative_recovery_columns,1)
        self.assertEqual(rlpr.manager.stats.fallback_count,0)

    def test_xlogx_preserves_tiny_representable_mass(self):
        x = np.array([0.,1e-120,1e-300])
        result = _xlogx(x)
        self.assertEqual(result[0],0.)
        self.assertLess(result[1],0.)
        self.assertLess(result[2],0.)
        np.testing.assert_allclose(result[1:],x[1:]*np.log(x[1:]),rtol=1e-14,atol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
