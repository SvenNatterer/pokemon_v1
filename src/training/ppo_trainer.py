"""
PPO Trainer Module for Recurrent Actor-Critic

Executes PPO optimization steps with clipped surrogate loss, value loss, and entropy regularization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, Any

from src.models import RecurrentPPOModel
from src.training.rollout_buffer import RecurrentRolloutBuffer


class PPOTrainer:
    """Manager for Recurrent PPO model updates."""

    def __init__(
        self,
        model: RecurrentPPOModel,
        lr: float = 3e-4,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        ppo_epochs: int = 4
    ):
        self.model = model
        self.optimizer = optim.Adam(self.model.net.parameters(), lr=lr)
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.ppo_epochs = ppo_epochs

    def train_on_buffer(self, buffer: RecurrentRolloutBuffer, last_value: float = 0.0) -> Dict[str, float]:
        """Performs PPO policy and value network updates on accumulated trajectories."""
        if len(buffer) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        advantages, returns = buffer.compute_gae(last_value=last_value)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Convert tensors to PyTorch
        device = self.model.device
        entity_ids = torch.tensor(np.array(buffer.entity_ids), dtype=torch.long, device=device)
        entity_features = torch.tensor(np.array(buffer.entity_features), dtype=torch.float32, device=device)
        global_status = torch.tensor(np.array(buffer.global_status), dtype=torch.float32, device=device)
        option_card_ids = torch.tensor(np.array(buffer.option_card_ids), dtype=torch.long, device=device)
        option_features = torch.tensor(np.array(buffer.option_features), dtype=torch.float32, device=device)
        action_mask = torch.tensor(np.array(buffer.action_mask), dtype=torch.float32, device=device)

        actions = torch.tensor(np.array(buffer.actions), dtype=torch.long, device=device)
        old_log_probs = torch.tensor(np.array(buffer.log_probs), dtype=torch.float32, device=device)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=device)
        advantages_t = torch.tensor(advantages, dtype=torch.float32, device=device)

        T = len(buffer)
        h_a = torch.zeros(1, 256, device=device)
        c_a = torch.zeros(1, 256, device=device)
        h_c = torch.zeros(1, 256, device=device)
        c_c = torch.zeros(1, 256, device=device)

        tot_policy_loss = 0.0
        tot_value_loss = 0.0
        tot_entropy = 0.0

        for _ in range(self.ppo_epochs):
            # Forward pass over trajectory
            masked_logits, values, _, _ = self.model.net(
                entity_ids=entity_ids,
                entity_features=entity_features,
                global_status=global_status,
                option_card_ids=option_card_ids,
                option_features=option_features,
                action_mask=action_mask,
                actor_state=(h_a, c_a),
                critic_state=(h_c, c_c)
            )

            # Compute Log Probs
            probs = torch.softmax(masked_logits, dim=-1)
            dist = torch.distributions.Categorical(probs=probs)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            # Ratio & Clipped Objective
            ratios = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratios * advantages_t
            surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages_t
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value Loss
            value_loss = nn.functional.mse_loss(values, returns_t)

            # Total Loss
            total_loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

            self.optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.model.net.parameters(), 0.5)
            self.optimizer.step()

            tot_policy_loss += policy_loss.item()
            tot_value_loss += value_loss.item()
            tot_entropy += entropy.item()

        return {
            "policy_loss": tot_policy_loss / self.ppo_epochs,
            "value_loss": tot_value_loss / self.ppo_epochs,
            "entropy": tot_entropy / self.ppo_epochs,
        }
