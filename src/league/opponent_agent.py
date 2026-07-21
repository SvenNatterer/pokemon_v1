import torch
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any

class OpponentAgent(ABC):
    """Base class for opponent agents in the Development Pool."""
    
    def __init__(self, opponent_spec: Dict[str, Any]):
        self.opponent_spec = opponent_spec
        self.deck_key = opponent_spec.get("deck_key", "base_deck")

    @abstractmethod
    def select_action(self, state_tensor: Any) -> int:
        """Selects an action given the state tensor from the opponent's perspective."""
        pass

class RandomAgent(OpponentAgent):
    def select_action(self, state_tensor: Any) -> int:
        mask = state_tensor.action_mask
        legal_actions = np.where(mask > 0)[0]
        if len(legal_actions) == 0:
            return 0 # Should not happen unless terminal
        return np.random.choice(legal_actions)

class HeuristicAnchorAgent(OpponentAgent):
    def select_action(self, state_tensor: Any) -> int:
        # Simple heuristic: pick the highest legal action index or similar
        # Real heuristic logic would be more complex
        mask = state_tensor.action_mask
        legal_actions = np.where(mask > 0)[0]
        if len(legal_actions) == 0:
            return 0
        return legal_actions[-1]

class ModelCheckpointAgent(OpponentAgent):
    def __init__(self, opponent_spec: Dict[str, Any]):
        super().__init__(opponent_spec)
        from src.models import RecurrentPPOModel
        self.model = RecurrentPPOModel()
        self.device = self.model.device
        
        path = opponent_spec.get("path")
        if path:
            try:
                self.model.net.load_state_dict(torch.load(path, map_location=self.device))
                self.model.net.eval()
            except Exception as e:
                print(f"Warning: Failed to load model from {path}: {e}")
                
        # We need hidden states for evaluation
        self.h_a = torch.zeros(1, 256, device=self.device)
        self.c_a = torch.zeros(1, 256, device=self.device)
        self.h_c = torch.zeros(1, 256, device=self.device)
        self.c_c = torch.zeros(1, 256, device=self.device)

    def select_action(self, state_tensor: Any) -> int:
        state = state_tensor
        e_ids = torch.tensor(state.entity_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        e_feats = torch.tensor(state.entity_features, dtype=torch.float32, device=self.device).unsqueeze(0)
        g_stat = torch.tensor(state.global_status, dtype=torch.float32, device=self.device).unsqueeze(0)
        opt_c_ids = torch.tensor(state.option_card_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        opt_feats = torch.tensor(state.option_features, dtype=torch.float32, device=self.device).unsqueeze(0)
        a_mask = torch.tensor(state.action_mask, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            masked_logits, _, (self.h_a, self.c_a), (self.h_c, self.c_c) = self.model.net(
                entity_ids=e_ids,
                entity_features=e_feats,
                global_status=g_stat,
                option_card_ids=opt_c_ids,
                option_features=opt_feats,
                action_mask=a_mask,
                actor_state=(self.h_a, self.c_a),
                critic_state=(self.h_c, self.c_c)
            )

        probs = torch.softmax(masked_logits[0], dim=-1)
        action = torch.argmax(probs).item() # Greedy for evaluation/opponent
        return action

class V5BModelAgent(OpponentAgent):
    def __init__(self, opponent_spec: Dict[str, Any]):
        super().__init__(opponent_spec)
        print("Deprecation Warning: Using legacy V5BModelAgent. This model expects the legacy 1500-float vector array. This will be removed in future versions.")
        # Legacy model loading goes here if needed.
        
    def select_action(self, state_tensor: Any) -> int:
        # Extract the legacy vector array from the state
        # In a real setup, this would be passed to the legacy policy model
        # legacy_vector = getattr(state_tensor, 'legacy_vector', None)
        
        # For now, fallback to random action since we don't have the V5B PyTorch model defined
        mask = state_tensor.action_mask
        legal_actions = np.where(mask > 0)[0]
        if len(legal_actions) == 0:
            return 0
        return np.random.choice(legal_actions)

def create_opponent_agent(opponent_spec: Dict[str, Any]) -> OpponentAgent:
    """Factory method for creating opponent agents based on their spec."""
    agent_type = opponent_spec.get("type")
    
    if agent_type == "rule_anchor":
        bot_id = opponent_spec.get("id")
        if bot_id == "random_bot":
            return RandomAgent(opponent_spec)
        else:
            return HeuristicAnchorAgent(opponent_spec)
    elif agent_type == "checkpoint":
        return ModelCheckpointAgent(opponent_spec)
    elif agent_type == "v5b_legacy":
        return V5BModelAgent(opponent_spec)
    
    return RandomAgent(opponent_spec)
