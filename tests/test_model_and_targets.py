"""Small independent scientific checks for the published observation and model APIs."""
from pathlib import Path
from types import SimpleNamespace
import math
import unittest

import torch
import numpy as np

from rlprm.core import naive_rl_layout_optimizer as naive
from rlprm.core import rlpr_layout_optimizer as hybrid
from rlprm.core.model_UERL_DeC import UERL
from rlprm.network import build_model, sample_paths


class ObservationTargetTests(unittest.TestCase):
    def test_raw_labels_do_not_reveal_the_initial_origin_flag(self):
        # Routes (0,1,2) and (1,2) generate the SAME raw observation (1,).
        # Only an additionally observed first-origin flag distinguishes their ODs.
        class Model:
            graph = SimpleNamespace(links=[0, 1, 2])
            model = SimpleNamespace(layers=[SimpleNamespace(weight=torch.zeros(1, dtype=torch.float64))])
            p = {2: torch.tensor([[0.,1.,0.,0.], [0.,0.,1.,0.],
                                 [0.,0.,0.,1.], [0.,0.,0.,1.]], dtype=torch.float64)}
            def _eval_p(self, **kwargs):
                pass
        ods = [(0, 2), (1, 2)]
        seq = {(0,2): np.tile(np.array([0,1,2,3])[:, None], (1, 16)),
               (1,2): np.tile(np.array([1,2,3,3])[:, None], (1, 16))}
        model = Model()
        original = naive.NaiveRLLayoutOptimizer(model, ods).estimate(
            layout=naive.LayoutConfig([1], {1: 1.}),
            cfg=naive.EvalConfig(num_samples=16, prior_seq_by_od=seq, exclude_origin=False, verbose=0))
        optimizer = hybrid.RLPRLayoutOptimizer(model, ods)
        raw = optimizer.estimate_expected_npre(layout=hybrid.LayoutConfig([1], {1: 1.}),
            cfg=hybrid.EvalConfig(prior_seq_by_od=seq, seed=0, verbose=0))
        extra_information = optimizer.estimate_expected_npre(layout=hybrid.LayoutConfig([1], {1: 1.}),
            cfg=hybrid.EvalConfig(prior_seq_by_od=seq, seed=0, verbose=0,
                                  od_observation_mode="paired_common_support"))
        self.assertAlmostEqual(original["H_od_post"], math.log(2), places=12)
        self.assertAlmostEqual(raw["H_od_post"], math.log(2), places=12)
        self.assertAlmostEqual(extra_information["H_od_post_raw"], math.log(2), places=12)
        self.assertAlmostEqual(extra_information["H_od_post_first_flag"], 0, places=12)

    def test_weighted_prior_and_posterior_match_hand_calculation(self):
        prior = hybrid.normalize_od_probabilities([(1,2), (3,4)], {(1,2): .8, (3,4): .2})
        self.assertAlmostEqual(hybrid.weighted_od_average({(1,2): .5, (3,4): 1.5}, prior), .7)
        posterior = hybrid.posterior_od_probabilities(prior, {(1,2): .25, (3,4): 1.})
        self.assertAlmostEqual(posterior[(1,2)], .5)
        self.assertAlmostEqual(posterior[(3,4)], .5)
        with self.assertRaises(ValueError):
            hybrid.normalize_od_probabilities([(1,2), (3,4)], {(1,2): .8})


class ModelBoundaryTests(unittest.TestCase):
    def test_model_destination_row_terminates_on_first_arrival(self):
        # Include a real outgoing d->0 edge; it must be removed only at d.
        model = UERL.__new__(UERL)
        model.graph = SimpleNamespace(links=[0,1,2], senders=np.array([0,0,1,2]), receivers=np.array([1,2,2,0]))
        model.exp_v_edge = torch.tensor([.2,.4,.3,.05], dtype=torch.float64)
        model._eval_exp_v = lambda: None
        model.device = torch.device("cpu")
        model.loss_cal_way = "1"
        model.is_print = False
        model.p = {}
        self.assertEqual(model._eval_prob_ds([2], save_p=True), 1)
        probabilities = model.p[2].detach().cpu().numpy()
        np.testing.assert_array_equal(probabilities[2], [0,0,0,1])
        np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(4), atol=1e-14)

    def test_factory_has_explicit_double_precision_without_global_dtype_change(self):
        original_dtype = torch.get_default_dtype()
        data_dir = Path(__file__).resolve().parents[1] / "data/sioux_falls"
        model, _, _ = build_model(data_dir, [-2., 2., 0.])
        self.assertEqual(torch.get_default_dtype(), original_dtype)
        self.assertEqual(next(model.model.parameters()).dtype, torch.float64)
        samples = sample_paths(model, [(4, 67)], 8, 2026)
        self.assertEqual(samples[(4,67)].shape[1], 8)
        self.assertTrue((samples[(4,67)][0] == 4).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
