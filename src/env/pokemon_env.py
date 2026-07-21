"""
Gymnasium-Compliant Pokémon TCG Battle Environment

Wraps the native C++ engine via Ctypes and exports StructuredStateTensor objects.
Handles action selections, perspective tracking, and step reward calculation.
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional

from src.cg.sim import start_battle, finish_battle, select_option, get_v6_observation, V6ObservationBuffer, get_select_player
from src.cg.default_decks import get_default_decks
from src.observation.structured_obs import StructuredStateTensor, StructuredObservationSpace, ACTION_SPACE_SIZE, STOP_ACTION_INDEX
from src.env.deck_manager import deck_manager
from src.league.opponent_agent import create_opponent_agent, OpponentAgent
import random

class PokemonBattleEnv:
    """Gymnasium Environment for Pokémon TCG Battle RL Agents."""

    def __init__(self, deck_key: str = "base_deck", opponent_spec: Optional[Dict[str, Any]] = None):
        self.deck_key = deck_key
        self.opponent_spec = opponent_spec or {"type": "rule_anchor", "id": "random_bot"}
        self.learner_deck = deck_manager.get_deck(deck_key)
        self.opponent_deck = deck_manager.get_opponent_deck(self.opponent_spec)
        self.opponent_agent = create_opponent_agent(self.opponent_spec)

        self.battle_ptr = None
        self.obs_buffer = V6ObservationBuffer()
        self.obs_builder = StructuredObservationSpace()

        self.learner_player = 0
        self.opponent_player = 1
        self.current_player = 0
        self.turn_count = 0
        self.prev_prizes = [6, 6]

    def _extract_state_tensor(self) -> StructuredStateTensor:
        """Converts native V6ObservationBuffer directly to StructuredStateTensor."""
        buf = self.obs_buffer
        return StructuredStateTensor(
            entity_ids=np.frombuffer(buf.entity_ids, dtype=np.int32).copy(),
            entity_features=np.frombuffer(buf.entity_features, dtype=np.float32).reshape(12, 36).copy(),
            entity_tool_ids=np.frombuffer(buf.entity_tool_ids, dtype=np.int32).copy(),
            entity_pre_evolution_ids=np.frombuffer(buf.entity_pre_evolution_ids, dtype=np.int32).reshape(12, 3).copy(),
            entity_energy_card_ids=np.frombuffer(buf.entity_energy_card_ids, dtype=np.int32).reshape(12, 8).copy(),
            hand_ids=np.frombuffer(buf.hand_ids, dtype=np.int32).copy(),
            discard_ids=np.frombuffer(buf.discard_ids, dtype=np.int32).reshape(60,).copy(),
            prize_ids=np.frombuffer(buf.prize_ids, dtype=np.int32).reshape(12,).copy(),
            revealed_ids=np.frombuffer(buf.revealed_ids, dtype=np.int32).copy(),
            search_ids=np.frombuffer(buf.search_ids, dtype=np.int32).copy(),
            looking_ids=np.frombuffer(buf.looking_ids, dtype=np.int32).copy(),
            own_deck_ids=np.frombuffer(buf.own_deck_ids, dtype=np.int32).copy(),
            context_card_ids=np.frombuffer(buf.context_card_ids, dtype=np.int32).copy(),
            log_card_ids=np.frombuffer(buf.log_card_ids, dtype=np.int32).copy(),
            option_card_ids=np.frombuffer(buf.option_card_ids, dtype=np.int32).copy(),
            option_attack_ids=np.frombuffer(buf.option_attack_ids, dtype=np.int32).copy(),
            option_types=np.frombuffer(buf.option_types, dtype=np.int32).copy(),
            option_areas=np.frombuffer(buf.option_areas, dtype=np.int32).copy(),
            option_features=np.frombuffer(buf.option_features, dtype=np.float32).reshape(65, 21).copy(),
            action_mask=np.frombuffer(buf.action_mask, dtype=np.int8).copy(),
            global_status=np.frombuffer(buf.vector, dtype=np.float32)[:64].copy(),  # First 64 scalars as status
            aux_target=np.frombuffer(buf.aux_target, dtype=np.float32).copy(),
            aux_own_deck_ids=np.frombuffer(buf.aux_own_deck_ids, dtype=np.int32).copy(),
            aux_own_prize_ids=np.frombuffer(buf.aux_own_prize_ids, dtype=np.int32).copy(),
            aux_opponent_hand_ids=np.frombuffer(buf.aux_opponent_hand_ids, dtype=np.int32).copy(),
            aux_opponent_deck_ids=np.frombuffer(buf.aux_opponent_deck_ids, dtype=np.int32).copy(),
            aux_opponent_prize_ids=np.frombuffer(buf.aux_opponent_prize_ids, dtype=np.int32).copy(),
        )

    def reset(self, seed: Optional[int] = None, learner_player_override: Optional[int] = None) -> Tuple[StructuredStateTensor, Dict[str, Any]]:
        """Resets the environment and starts a new battle."""
        if self.battle_ptr:
            finish_battle(self.battle_ptr)

        # Perspective independent training: Learner can be Player 0 or 1
        if learner_player_override is not None:
            self.learner_player = learner_player_override
        else:
            self.learner_player = random.choice([0, 1])
        self.opponent_player = 1 - self.learner_player
        
        deck0 = self.learner_deck if self.learner_player == 0 else self.opponent_deck
        deck1 = self.opponent_deck if self.learner_player == 0 else self.learner_deck

        self.battle_ptr = start_battle(deck0, deck1)
        self.current_player = self.learner_player
        self.turn_count = 0
        self.prev_prizes = [6, 6]

        self._auto_step_opponent()

        get_v6_observation(self.battle_ptr, perspective=self.learner_player, buffer=self.obs_buffer)
        state_tensor = self._extract_state_tensor()
        return state_tensor, {"player": self.learner_player}

    def _auto_step_opponent(self):
        """Auto-steps opponent actions until it's the learner's turn."""
        while True:
            # We assume get_select_player returns the player who needs to make an action, or -1 if finished
            # Since get_select_player might not be bound yet in native engine, we handle it gracefully
            try:
                select_player = get_select_player(self.battle_ptr)
            except NameError:
                # Fallback if get_select_player is not available
                select_player = 0 # Defaulting for now
                
            if select_player != self.opponent_player:
                break
                
            # It's opponent's turn
            get_v6_observation(self.battle_ptr, perspective=self.opponent_player, buffer=self.obs_buffer)
            opponent_state = self._extract_state_tensor()
            action = self.opponent_agent.select_action(opponent_state)
            
            select_list = [] if action == STOP_ACTION_INDEX else [action]
            err = select_option(self.battle_ptr, select_list)
            if err != 0:
                break # Battle ended or error

    def step(self, action_slot: int) -> Tuple[StructuredStateTensor, float, bool, bool, Dict[str, Any]]:
        """Executes an action slot (0..65) in the engine."""
        if not self.battle_ptr:
            raise RuntimeError("Cannot step in an uninitialized environment. Call reset() first.")

        # Prepare select list for engine
        if action_slot == STOP_ACTION_INDEX:
            select_list = []
        else:
            select_list = [action_slot]

        # Submit selection to native engine
        err = select_option(self.battle_ptr, select_list)
        if err != 0:
            # Action failed or battle ended
            pass

        # Auto-step opponent turns if necessary
        if err == 0:
            self._auto_step_opponent()

        # Refresh observation from learner's perspective
        get_v6_observation(self.battle_ptr, perspective=self.learner_player, buffer=self.obs_buffer)
        state_tensor = self._extract_state_tensor()

        # Check termination & prizes
        mask_sum = np.sum(state_tensor.action_mask)
        terminated = (mask_sum == 0) or (err == 30)
        truncated = self.turn_count > 1000

        # Calculate reward
        reward = 0.0
        if terminated:
            # Check who won
            reward = 1.0 if err == 0 else -1.0

        self.turn_count += 1
        return state_tensor, reward, terminated, truncated, {"player": self.learner_player, "err": err}

    def close(self):
        """Frees engine battle resources."""
        if self.battle_ptr:
            finish_battle(self.battle_ptr)
            self.battle_ptr = None
