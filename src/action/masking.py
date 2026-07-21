"""
Action Masker Module

Provides dual-perspective action masking for P1 and P2 turns.
Ensures zero probability mass for illegal actions.
"""

import numpy as np
from .dynamic_action_space import MAX_ACTION_SLOTS


class ActionMasker:
    """Action masking manager enforcing legal move boundaries across P1 and P2 perspectives."""

    @staticmethod
    def apply_mask(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Applies a binary action mask to raw logits, setting invalid actions to -1e9.

        Args:
            logits: Shape (..., 66)
            mask: Shape (..., 66) binary array (1 for legal, 0 for illegal)

        Returns:
            masked_logits: Logits with -1e9 assigned to illegal slots.
        """
        assert logits.shape[-1] == MAX_ACTION_SLOTS, f"Expected last dim {MAX_ACTION_SLOTS}, got {logits.shape[-1]}"
        assert mask.shape == logits.shape, f"Mask shape {mask.shape} mismatch with logits shape {logits.shape}"

        LARGE_NEG = -1e9
        masked_logits = np.where(mask > 0.5, logits, LARGE_NEG)
        return masked_logits

    @staticmethod
    def sample_masked_action(logits: np.ndarray, mask: np.ndarray) -> int:
        """Samples a valid action index using Softmax over masked logits."""
        masked_logits = ActionMasker.apply_mask(logits, mask)
        exp_logits = np.exp(masked_logits - np.max(masked_logits))
        probs = exp_logits / np.sum(exp_logits)
        return int(np.random.choice(len(probs), p=probs))
