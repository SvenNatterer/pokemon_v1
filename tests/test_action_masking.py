"""
Unit tests for dynamic action space formatting and action masking.
"""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.action.dynamic_action_space import DynamicActionSpace, MAX_ACTION_SLOTS, STOP_ACTION_INDEX
from src.action.masking import ActionMasker


class TestActionMasking(unittest.TestCase):

    def setUp(self):
        self.action_space = DynamicActionSpace(option_dim=16)

    def test_format_candidate_options_limit(self):
        raw_options = [np.random.randn(16).astype(np.float32) for _ in range(10)]
        features, mask = self.action_space.format_candidate_options(raw_options, stop_allowed=True)

        self.assertEqual(features.shape, (66, 16))
        self.assertEqual(mask.shape, (66,))
        self.assertEqual(np.sum(mask[:10]), 10.0)
        self.assertEqual(np.sum(mask[10:65]), 0.0)
        self.assertEqual(mask[STOP_ACTION_INDEX], 1.0)

    def test_apply_mask(self):
        logits = np.zeros((66,), dtype=np.float32)
        mask = np.zeros((66,), dtype=np.float32)
        mask[0] = 1.0
        mask[STOP_ACTION_INDEX] = 1.0

        masked_logits = ActionMasker.apply_mask(logits, mask)
        self.assertEqual(masked_logits[0], 0.0)
        self.assertEqual(masked_logits[STOP_ACTION_INDEX], 0.0)
        self.assertLess(masked_logits[1], -1e8)


if __name__ == "__main__":
    unittest.main()
