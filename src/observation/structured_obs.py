"""
Structured Relational Observation Representation

Complete Python implementation matching the native GetV6Observation relational C++ encoder.
Includes entity tensors, card ID arrays, option feature candidate arrays, global status tensors,
and privileged auxiliary targets for representation learning.
"""

from dataclasses import dataclass
import numpy as np

# Constants matching RelationalObservation.cpp & env_wrapper.py
ENTITY_SLOTS = 12
ENTITY_FEATURE_DIM = 36
MAX_ENTITY_PRE_EVOLUTIONS = 3
MAX_ENTITY_ENERGY_CARDS = 8

HAND_CARD_SLOTS = 24
DISCARD_CARD_SLOTS = 30  # per player (total 60)
REVEALED_CARD_SLOTS = 120
PRIZE_CARD_SLOTS = 6     # per player (total 12)
DECK_LIST_SLOTS = 60
SEARCH_CARD_SLOTS = 60
LOOKING_CARD_SLOTS = 60
CONTEXT_CARD_SLOTS = 3
LOG_CARD_SLOTS = 10

MAX_OPTION_SLOTS = 65
OPTION_FEATURE_DIM = 21
ACTION_SPACE_SIZE = 66   # 65 legal options + 1 STOP action
STOP_ACTION_INDEX = 65

GLOBAL_STATUS_DIM = 64
AUX_TARGET_DIM = 2000


@dataclass
class StructuredStateTensor:
    """Dataclass holding all relational observation components matching C++ GetV6Observation."""
    # 1. Entity Arrays
    entity_ids: np.ndarray               # Shape: (12,)
    entity_features: np.ndarray          # Shape: (12, 36)
    entity_tool_ids: np.ndarray          # Shape: (12,)
    entity_pre_evolution_ids: np.ndarray # Shape: (12, 3)
    entity_energy_card_ids: np.ndarray   # Shape: (12, 8)

    # 2. Card ID Arrays
    hand_ids: np.ndarray                 # Shape: (24,)
    discard_ids: np.ndarray              # Shape: (60,) -> 30 for P1, 30 for P2
    prize_ids: np.ndarray                # Shape: (12,) -> 6 for P1, 6 for P2
    revealed_ids: np.ndarray             # Shape: (120,)
    search_ids: np.ndarray               # Shape: (60,)
    looking_ids: np.ndarray              # Shape: (60,)
    own_deck_ids: np.ndarray             # Shape: (60,)
    context_card_ids: np.ndarray         # Shape: (3,) -> context, effect, stadium
    log_card_ids: np.ndarray             # Shape: (10,) -> 5 pairs of (card_id, target_card_id)

    # 3. Option Features & Action Mask (65 Candidates + 1 STOP Action)
    option_card_ids: np.ndarray          # Shape: (65,)
    option_attack_ids: np.ndarray        # Shape: (65,)
    option_types: np.ndarray             # Shape: (65,)
    option_areas: np.ndarray             # Shape: (65,)
    option_features: np.ndarray          # Shape: (65, 21)
    action_mask: np.ndarray              # Shape: (66,)

    # 4. Global Status Tensor
    global_status: np.ndarray            # Shape: (64,)

    # 5. Privileged Auxiliary Targets (Optional / Training Mode)
    aux_target: np.ndarray               # Shape: (2000,)
    aux_own_deck_ids: np.ndarray         # Shape: (60,)
    aux_own_prize_ids: np.ndarray        # Shape: (6,)
    aux_opponent_hand_ids: np.ndarray    # Shape: (24,)
    aux_opponent_deck_ids: np.ndarray    # Shape: (60,)
    aux_opponent_prize_ids: np.ndarray   # Shape: (6,)

    def validate(self) -> bool:
        """Validate observation tensor dimensions."""
        assert self.entity_ids.shape == (ENTITY_SLOTS,), f"entity_ids shape mismatch: {self.entity_ids.shape}"
        assert self.entity_features.shape == (ENTITY_SLOTS, ENTITY_FEATURE_DIM), f"entity_features shape mismatch: {self.entity_features.shape}"
        assert self.entity_pre_evolution_ids.shape == (ENTITY_SLOTS, MAX_ENTITY_PRE_EVOLUTIONS), f"entity_pre_evolution_ids shape mismatch: {self.entity_pre_evolution_ids.shape}"
        assert self.entity_energy_card_ids.shape == (ENTITY_SLOTS, MAX_ENTITY_ENERGY_CARDS), f"entity_energy_card_ids shape mismatch: {self.entity_energy_card_ids.shape}"
        assert self.option_features.shape == (MAX_OPTION_SLOTS, OPTION_FEATURE_DIM), f"option_features shape mismatch: {self.option_features.shape}"
        assert self.action_mask.shape == (ACTION_SPACE_SIZE,), f"action_mask shape mismatch: {self.action_mask.shape}"
        assert self.global_status.shape == (GLOBAL_STATUS_DIM,), f"global_status shape mismatch: {self.global_status.shape}"
        return True


class StructuredObservationSpace:
    """Builder for complete relational observation representations matching native C++ output."""

    def create_empty_state(self) -> StructuredStateTensor:
        """Creates a zero-initialized default relational state tensor."""
        return StructuredStateTensor(
            entity_ids=np.zeros(ENTITY_SLOTS, dtype=np.int32),
            entity_features=np.zeros((ENTITY_SLOTS, ENTITY_FEATURE_DIM), dtype=np.float32),
            entity_tool_ids=np.zeros(ENTITY_SLOTS, dtype=np.int32),
            entity_pre_evolution_ids=np.zeros((ENTITY_SLOTS, MAX_ENTITY_PRE_EVOLUTIONS), dtype=np.int32),
            entity_energy_card_ids=np.zeros((ENTITY_SLOTS, MAX_ENTITY_ENERGY_CARDS), dtype=np.int32),
            hand_ids=np.zeros(HAND_CARD_SLOTS, dtype=np.int32),
            discard_ids=np.zeros(DISCARD_CARD_SLOTS * 2, dtype=np.int32),
            prize_ids=np.zeros(PRIZE_CARD_SLOTS * 2, dtype=np.int32),
            revealed_ids=np.zeros(REVEALED_CARD_SLOTS, dtype=np.int32),
            search_ids=np.zeros(SEARCH_CARD_SLOTS, dtype=np.int32),
            looking_ids=np.zeros(LOOKING_CARD_SLOTS, dtype=np.int32),
            own_deck_ids=np.zeros(DECK_LIST_SLOTS, dtype=np.int32),
            context_card_ids=np.zeros(CONTEXT_CARD_SLOTS, dtype=np.int32),
            log_card_ids=np.zeros(LOG_CARD_SLOTS, dtype=np.int32),
            option_card_ids=np.zeros(MAX_OPTION_SLOTS, dtype=np.int32),
            option_attack_ids=np.zeros(MAX_OPTION_SLOTS, dtype=np.int32),
            option_types=np.zeros(MAX_OPTION_SLOTS, dtype=np.int32),
            option_areas=np.zeros(MAX_OPTION_SLOTS, dtype=np.int32),
            option_features=np.zeros((MAX_OPTION_SLOTS, OPTION_FEATURE_DIM), dtype=np.float32),
            action_mask=np.zeros(ACTION_SPACE_SIZE, dtype=np.int8),
            global_status=np.zeros(GLOBAL_STATUS_DIM, dtype=np.float32),
            aux_target=np.zeros(AUX_TARGET_DIM, dtype=np.float32),
            aux_own_deck_ids=np.zeros(DECK_LIST_SLOTS, dtype=np.int32),
            aux_own_prize_ids=np.zeros(PRIZE_CARD_SLOTS, dtype=np.int32),
            aux_opponent_hand_ids=np.zeros(HAND_CARD_SLOTS, dtype=np.int32),
            aux_opponent_deck_ids=np.zeros(DECK_LIST_SLOTS, dtype=np.int32),
            aux_opponent_prize_ids=np.zeros(PRIZE_CARD_SLOTS, dtype=np.int32),
        )
