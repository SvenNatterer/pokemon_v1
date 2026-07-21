"""
Integration test for native C++ engine binding.
"""

import unittest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.cg.sim import start_battle, finish_battle, get_v6_observation, V6ObservationBuffer
from src.cg.default_decks import get_default_decks


class TestNativeEngine(unittest.TestCase):

    def test_battle_start_and_observation(self):
        deck0, deck1 = get_default_decks()
        battle_ptr = start_battle(deck0, deck1)
        self.assertIsNotNone(battle_ptr)
        self.assertNotEqual(battle_ptr, 0)

        buf = V6ObservationBuffer()
        err = get_v6_observation(battle_ptr, perspective=0, buffer=buf)
        self.assertEqual(err, 0)

        # Check action mask has at least one legal move
        action_sum = sum(buf.action_mask)
        self.assertGreater(action_sum, 0)

        finish_battle(battle_ptr)


if __name__ == "__main__":
    unittest.main()
