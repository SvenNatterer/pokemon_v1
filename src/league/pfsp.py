"""
Prioritized Fictitious Self-Play (PFSP-lite) Opponent Pool

Prevents catastrophic forgetting by sampling opponents from a weighted historical checkpoint pool
and rule-based anchor bots.
"""

import random
from typing import List, Dict, Any


class CheckpointPool:
    """Manages historical model checkpoints and winrate tracking."""

    def __init__(self, max_capacity: int = 50):
        self.max_capacity = max_capacity
        self.checkpoints: List[Dict[str, Any]] = []

    def add_checkpoint(self, path: str, step: int, score: float = 0.5, deck_key: str = "base_deck", is_v5b: bool = False):
        """Adds a new checkpoint to the pool."""
        entry = {
            "path": path, 
            "step": step, 
            "score": score, 
            "winrate_vs_latest": 0.5,
            "deck_key": deck_key,
            "is_v5b": is_v5b
        }
        self.checkpoints.append(entry)
        if len(self.checkpoints) > self.max_capacity:
            self.checkpoints.pop(0)  # Remove oldest

    def get_all(self) -> List[Dict[str, Any]]:
        return self.checkpoints


class PFSPSampler:
    """Prioritized Fictitious Self-Play opponent sampler."""

    def __init__(self, pool: CheckpointPool, anchor_weight: float = 0.2):
        self.pool = pool
        self.anchor_weight = anchor_weight
        self.rule_based_anchors = ["random_bot", "heuristic_bot", "rule_anchor_v1"]

    def sample_opponent(self) -> Dict[str, Any]:
        """Samples an opponent checkpoint or rule-based anchor according to PFSP weighting."""
        if random.random() < self.anchor_weight or not self.pool.checkpoints:
            # Sample rule-based anchor
            bot_name = random.choice(self.rule_based_anchors)
            # Anchors default to base_deck for now
            return {"type": "rule_anchor", "id": bot_name, "deck_key": "base_deck"}

        # PFSP weighting: prefer opponents with winrates close to 50% vs current model
        checkpoints = self.pool.get_all()
        weights = [1.0 / (abs(c["winrate_vs_latest"] - 0.5) + 0.1) for c in checkpoints]
        total_weight = sum(weights)
        norm_weights = [w / total_weight for w in weights]

        selected = random.choices(checkpoints, weights=norm_weights, k=1)[0]
        
        agent_type = "v5b_legacy" if selected.get("is_v5b") else "checkpoint"
        
        return {
            "type": agent_type, 
            "path": selected["path"], 
            "step": selected["step"],
            "deck_key": selected["deck_key"]
        }
