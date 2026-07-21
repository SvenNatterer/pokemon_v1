import os
import yaml
from typing import List, Dict, Any, Optional

class DeckManager:
    """Manages deck definitions and model-deck bindings."""
    
    def __init__(self, registry_path: Optional[str] = None):
        if registry_path is None:
            # Default to decks/registry.yaml
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            registry_path = os.path.join(base_dir, "decks", "registry.yaml")
        
        self.registry_path = registry_path
        self.decks = {}
        self._load_registry()

    def _load_registry(self):
        """Loads all decks from the YAML registry."""
        if not os.path.exists(self.registry_path):
            print(f"Warning: Deck registry not found at {self.registry_path}")
            return
            
        with open(self.registry_path, "r") as f:
            data = yaml.safe_load(f)
            if data and "decks" in data:
                for deck_key, deck_info in data["decks"].items():
                    self.decks[deck_key] = deck_info.get("cards", [])
                    
    def get_deck(self, deck_key: str) -> List[int]:
        """Loads a 60-card list for a given deck key. Defaults to base_deck if not found."""
        if deck_key not in self.decks:
            print(f"Warning: Deck '{deck_key}' not found in registry. Using base_deck.")
            return self.decks.get("base_deck", [1] * 60) # fallback
        return self.decks[deck_key]
        
    def get_opponent_deck(self, opponent_spec: Dict[str, Any]) -> List[int]:
        """Fetches the fixed assigned deck for an opponent model."""
        # Check if the opponent spec defines a fixed deck
        deck_key = opponent_spec.get("deck_key", "base_deck")
        return self.get_deck(deck_key)

# Global instance for easy access
deck_manager = DeckManager()
