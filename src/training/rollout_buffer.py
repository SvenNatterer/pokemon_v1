"""
Rollout Buffer for Recurrent PPO Training
"""

import torch
import numpy as np
from typing import List, Dict, Tuple
from src.observation.structured_obs import StructuredStateTensor


class RecurrentRolloutBuffer:
    """Stores trajectory steps for PPO updating with Generalized Advantage Estimation (GAE)."""

    def __init__(self, capacity: int = 1024):
        self.capacity = capacity
        self.reset()

    def reset(self):
        self.entity_ids: List[np.ndarray] = []
        self.entity_features: List[np.ndarray] = []
        self.global_status: List[np.ndarray] = []
        self.option_card_ids: List[np.ndarray] = []
        self.option_features: List[np.ndarray] = []
        self.action_mask: List[np.ndarray] = []

        self.actions: List[int] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.dones: List[bool] = []

    def add(
        self,
        state: StructuredStateTensor,
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        done: bool
    ):
        """Adds a single step transition into the buffer."""
        self.entity_ids.append(state.entity_ids)
        self.entity_features.append(state.entity_features)
        self.global_status.append(state.global_status)
        self.option_card_ids.append(state.option_card_ids)
        self.option_features.append(state.option_features)
        self.action_mask.append(state.action_mask)

        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_gae(self, last_value: float, gamma: float = 0.99, gae_lambda: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
        """Computes Generalized Advantage Estimation (GAE) and Discounted Returns."""
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values + [last_value], dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)

        advantages = np.zeros_like(rewards)
        last_gae = 0.0

        for t in reversed(range(len(rewards))):
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * values[t + 1] * next_non_terminal - values[t]
            advantages[t] = last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae

        returns = advantages + values[:-1]
        return advantages, returns

    def __len__(self):
        return len(self.actions)
