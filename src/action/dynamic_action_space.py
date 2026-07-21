"""
Dynamic Action Space Definition

Handles candidate options scoring over a dynamic, compact space.
Fixed slot size: MAX_ACTION_SLOTS = 66 (65 options + 1 STOP action).
"""

import numpy as np

MAX_OPTION_SLOTS = 65
STOP_ACTION_INDEX = 65
MAX_ACTION_SLOTS = 66


class DynamicActionSpace:
    """Encapsulates the 66-slot dynamic candidate action space."""

    def __init__(self, option_dim: int = 16):
        self.option_dim = option_dim
        self.max_option_slots = MAX_OPTION_SLOTS
        self.stop_action_index = STOP_ACTION_INDEX
        self.max_action_slots = MAX_ACTION_SLOTS

    def format_candidate_options(self, raw_options: list[np.ndarray], stop_allowed: bool) -> tuple[np.ndarray, np.ndarray]:
        """Formats raw engine option embeddings into fixed 66-slot feature and mask tensors.

        Args:
            raw_options: List of feature vectors for legal engine options (length <= 65).
            stop_allowed: Boolean indicating if STOP action is legal.

        Returns:
            option_features: Array of shape (66, option_dim)
            action_mask: Binary mask array of shape (66,)
        """
        num_legal = min(len(raw_options), self.max_option_slots)

        features = np.zeros((self.max_action_slots, self.option_dim), dtype=np.float32)
        mask = np.zeros((self.max_action_slots,), dtype=np.float32)

        for i in range(num_legal):
            features[i] = raw_options[i]
            mask[i] = 1.0

        if stop_allowed:
            mask[self.stop_action_index] = 1.0

        return features, mask
