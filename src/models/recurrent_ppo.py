"""
Compact Recurrent PPO Model Architecture (V6-Compact Relational Approach)

Key Features:
- Shared entity encoder processing 12 entity slots (12 x 36 features + card IDs), card arrays, and global status
- Option encoder processing 65 legal option candidates (65 x 21 features + option IDs)
- Single-layer 256-unit LSTM for Actor
- Single-layer 256-unit LSTM for Critic
- 66-slot dynamic action option scoring with masking support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SharedEntityEncoder(nn.Module):
    """Shared relational encoder for board entities, card ID arrays, and global status."""

    def __init__(
        self,
        num_card_types: int = 2000,
        card_embed_dim: int = 32,
        entity_feature_dim: int = 36,
        option_feature_dim: int = 21,
        global_status_dim: int = 64,
        embed_dim: int = 128
    ):
        super().__init__()
        # Card ID Embedding lookup table
        self.card_embedding = nn.Embedding(num_card_types, card_embed_dim, padding_idx=0)

        # Entity Slot MLP: (36 dense features + 32 card embedding) -> 64
        self.entity_mlp = nn.Sequential(
            nn.Linear(entity_feature_dim + card_embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embed_dim)
        )

        # Global Status MLP
        self.status_mlp = nn.Sequential(
            nn.Linear(global_status_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embed_dim)
        )

        # Fusion MLP
        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.ReLU()
        )

    def forward(
        self,
        entity_ids: torch.Tensor,        # (B, 12)
        entity_features: torch.Tensor,   # (B, 12, 36)
        global_status: torch.Tensor      # (B, 64)
    ) -> torch.Tensor:
        # Embed card IDs for entity slots
        card_embs = self.card_embedding(entity_ids.clamp(0, 1999)) # (B, 12, 32)

        # Concatenate entity features and card embeddings
        combined_entities = torch.cat([entity_features, card_embs], dim=-1) # (B, 12, 68)

        # Entity pooling across 12 slots
        entity_emb = self.entity_mlp(combined_entities).mean(dim=1)  # (B, embed_dim)

        # Global status embedding
        status_emb = self.status_mlp(global_status)                  # (B, embed_dim)

        # Fused state representation
        fused = torch.cat([entity_emb, status_emb], dim=-1)
        return self.fusion_mlp(fused)                                # (B, 256)


class CompactActorCritic(nn.Module):
    """Compact Recurrent Actor-Critic with 256-unit single-layer LSTMs."""

    def __init__(
        self,
        num_card_types: int = 2000,
        card_embed_dim: int = 32,
        option_feature_dim: int = 21,
        lstm_units: int = 256
    ):
        super().__init__()
        self.lstm_units = lstm_units

        # Shared Entity Encoder
        self.entity_encoder = SharedEntityEncoder(
            num_card_types=num_card_types,
            card_embed_dim=card_embed_dim,
            option_feature_dim=option_feature_dim,
            embed_dim=128
        )

        # Recurrent Core
        self.actor_lstm = nn.LSTMCell(256, lstm_units)
        self.critic_lstm = nn.LSTMCell(256, lstm_units)

        # Option Candidate Encoder: (21 candidate features + 32 card embedding) -> 256
        self.option_encoder = nn.Sequential(
            nn.Linear(option_feature_dim + card_embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, lstm_units)
        )

        # Value Head
        self.critic_head = nn.Linear(lstm_units, 1)

    def forward(
        self,
        entity_ids: torch.Tensor,         # (B, 12)
        entity_features: torch.Tensor,    # (B, 12, 36)
        global_status: torch.Tensor,      # (B, 64)
        option_card_ids: torch.Tensor,    # (B, 65)
        option_features: torch.Tensor,    # (B, 65, 21)
        action_mask: torch.Tensor,        # (B, 66)
        actor_state: Tuple[torch.Tensor, torch.Tensor] = None,
        critic_state: Tuple[torch.Tensor, torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:

        # 1. State Feature Fusion
        state_embed = self.entity_encoder(entity_ids, entity_features, global_status)

        # Initialize states if None or batch size mismatch
        B = state_embed.size(0)
        device = state_embed.device
        if actor_state is None or actor_state[0].size(0) != B:
            actor_state = (torch.zeros(B, self.lstm_units, device=device), torch.zeros(B, self.lstm_units, device=device))
        if critic_state is None or critic_state[0].size(0) != B:
            critic_state = (torch.zeros(B, self.lstm_units, device=device), torch.zeros(B, self.lstm_units, device=device))

        # 2. Recurrent Updates
        h_a, c_a = self.actor_lstm(state_embed, actor_state)
        h_c, c_c = self.critic_lstm(state_embed, critic_state)

        # 3. Dynamic Option Scoring (65 options + 1 STOP action)
        opt_card_embs = self.entity_encoder.card_embedding(option_card_ids.clamp(0, 1999)) # (B, 65, 32)
        combined_opt_features = torch.cat([option_features, opt_card_embs], dim=-1)           # (B, 65, 53)
        opt_embeds = self.option_encoder(combined_opt_features)                                # (B, 65, 256)

        # Compute dot-product scores for the 65 option candidates
        option_logits = torch.bmm(opt_embeds, h_a.unsqueeze(-1)).squeeze(-1)                  # (B, 65)

        # Append STOP action score (computed via direct dot product with STOP projection vector or bias)
        stop_logit = (h_a * 0.1).sum(dim=-1, keepdim=True)                                     # (B, 1)
        logits = torch.cat([option_logits, stop_logit], dim=-1)                               # (B, 66)

        # 4. Action Masking (-1e9 for invalid options)
        LARGE_NEG = -1e9
        masked_logits = torch.where(action_mask > 0.5, logits, torch.tensor(LARGE_NEG, device=logits.device))

        # 5. Value Prediction
        value = self.critic_head(h_c).squeeze(-1)

        return masked_logits, value, (h_a, c_a), (h_c, c_c)


class RecurrentPPOModel:
    """Wrapper class managing initialization and checkpointing for CompactActorCritic."""

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.net = CompactActorCritic().to(self.device)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)
