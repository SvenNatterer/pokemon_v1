"""
Standard Deck Configurations for Training & Self-Play
"""

import os
import yaml

BASE_DECK = [
    756, 756, 756, 756, 24, 24, 24, 24, 46, 46, 46, 46, 99, 99, 124, 124,
    1121, 1121, 1121, 1121, 1227, 1227, 1227, 1227, 1182, 1182, 1097, 1097, 1116, 1116,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2
]

REGISTRY_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "decks", "registry.yaml")


def load_registry() -> dict:
    """Loads the central deck registry YAML file."""
    if not os.path.exists(REGISTRY_PATH):
        return {}
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("decks", {}) if data else {}


def load_deck_by_key(key: str = "base_deck") -> list[int]:
    """Loads a 60-card list for a given deck key from registry.yaml."""
    registry = load_registry()
    if key in registry and "cards" in registry[key]:
        cards = registry[key]["cards"]
        if isinstance(cards, list) and len(cards) == 60:
            return [int(c) for c in cards]
    return list(BASE_DECK)


def get_default_decks() -> tuple[list[int], list[int]]:
    """Returns two standard 60-card starter decks."""
    deck0 = load_deck_by_key("base_deck")
    deck1 = load_deck_by_key("base_deck")
    return deck0, deck1

