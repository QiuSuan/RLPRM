import unittest

import numpy as np

from examples.paper_toy import calculate
from rlprm.paper_example import check_frozen_population


class PaperExampleTests(unittest.TestCase):
    def test_paper_three_sensor_values_match_reported_rounding(self):
        expected = [(0.337, .327, .5), (.419, .407, .3), (.529, .514, .2)]
        for link, (h, npre, pfcr) in zip((2, 3, 4), expected):
            value = calculate(link, 1.)
            self.assertEqual(round(value["expected_posterior_entropy_nats"], 3), h)
            self.assertEqual(round(value["npre"], 3), npre)
            self.assertEqual(value["pfcr"], pfcr)

    def test_missed_detection_extension_is_exact_and_labeled(self):
        value = calculate(2, .75)
        np.testing.assert_allclose(value["observations"]["empty"]["posterior"], [.2, .48, .32])
        self.assertEqual(value["observations"]["empty"]["probability"], .625)
        self.assertEqual(value["pfcr"], .375)
        self.assertIn("extension", value["scope"])

    def test_zero_detection_has_no_information(self):
        value = calculate(2, 0.)
        self.assertEqual(value["npre"], 1.)
        self.assertEqual(value["pfcr"], 0.)
        self.assertIsNone(value["observations"]["detected"]["posterior"])

    def test_population_validator_rejects_non_first_arrival(self):
        metadata = {"sample_count_per_od": 2, "num_links": 2, "od_pairs": [[0, 1]], "num_od_pairs": 1}
        transitions = {"d_1": np.array([[0., 1., 0.], [0., 0., 1.], [0., 0., 1.]])}
        samples = {"0_1": np.array([[0, 0], [1, 1], [2, 2]])}
        self.assertEqual(check_frozen_population(metadata, transitions, samples), 2)
        samples["0_1"][2, 0] = 0
        with self.assertRaisesRegex(ValueError, "Non-first-arrival"):
            check_frozen_population(metadata, transitions, samples)


if __name__ == "__main__":
    unittest.main()
