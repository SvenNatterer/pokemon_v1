"""
Unit tests for relational observation space matching native GetV6Observation structure.
"""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.observation.structured_obs import (
    StructuredObservationSpace,
    StructuredStateTensor,
    ENTITY_SLOTS,
    ENTITY_FEATURE_DIM,
    OPTION_FEATURE_DIM,
    MAX_OPTION_SLOTS,
    ACTION_SPACE_SIZE,
    GLOBAL_STATUS_DIM,
)


class TestRelationalObservation(unittest.TestCase):

    def setUp(self):
        self.obs_builder = StructuredObservationSpace()

    def test_relational_state_dimensions(self):
        state = self.obs_builder.create_empty_state()
        self.assertTrue(state.validate())

        # 1. Entity Arrays
        self.assertEqual(state.entity_ids.shape, (12,))
        self.assertEqual(state.entity_features.shape, (12, 36))
        self.assertEqual(state.entity_tool_ids.shape, (12,))
        self.assertEqual(state.entity_pre_evolution_ids.shape, (12, 3))
        self.assertEqual(state.entity_energy_card_ids.shape, (12, 8))

        # 2. Card ID Arrays
        self.assertEqual(state.hand_ids.shape, (24,))
        self.assertEqual(state.discard_ids.shape, (60,))
        self.assertEqual(state.prize_ids.shape, (12,))
        self.assertEqual(state.revealed_ids.shape, (120,))
        self.assertEqual(state.search_ids.shape, (60,))
        self.assertEqual(state.looking_ids.shape, (60,))
        self.assertEqual(state.own_deck_ids.shape, (60,))
        self.assertEqual(state.context_card_ids.shape, (3,))
        self.assertEqual(state.log_card_ids.shape, (10,))

        # 3. Option Features & Action Mask
        self.assertEqual(state.option_card_ids.shape, (65,))
        self.assertEqual(state.option_attack_ids.shape, (65,))
        self.assertEqual(state.option_types.shape, (65,))
        self.assertEqual(state.option_areas.shape, (65,))
        self.assertEqual(state.option_features.shape, (65, 21))
        self.assertEqual(state.action_mask.shape, (66,))

        # 4. Global Status Tensor
        self.assertEqual(state.global_status.shape, (64,))

        # 5. Privileged Auxiliary Targets
        self.assertEqual(state.aux_target.shape, (2000,))
        self.assertEqual(state.aux_own_deck_ids.shape, (60,))
        self.assertEqual(state.aux_own_prize_ids.shape, (6,))
        self.assertEqual(state.aux_opponent_hand_ids.shape, (24,))
        self.assertEqual(state.aux_opponent_deck_ids.shape, (60,))
        self.assertEqual(state.aux_opponent_prize_ids.shape, (6,))


if __name__ == "__main__":
    unittest.main()
