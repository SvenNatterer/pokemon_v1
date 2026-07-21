import pytest
from unittest.mock import patch, MagicMock

from src.env.deck_manager import DeckManager
from src.env.pokemon_env import PokemonBattleEnv
from src.env.vec_env import SubprocVectorBattleEnv
from src.league.opponent_agent import create_opponent_agent, V5BModelAgent
from src.league.pfsp import CheckpointPool, PFSPSampler

def test_deck_manager():
    # Use default base_deck to test if it loads anything
    dm = DeckManager()
    deck = dm.get_deck("base_deck")
    assert isinstance(deck, list)
    assert len(deck) > 0  # Assuming base deck exists or fallback triggers
    
    # Test opponent binding
    opp_spec = {"type": "rule_anchor", "id": "random_bot", "deck_key": "base_deck"}
    opp_deck = dm.get_opponent_deck(opp_spec)
    assert opp_deck == deck

def test_perspective_assignment():
    env = PokemonBattleEnv()
    
    # Test override
    _, info = env.reset(learner_player_override=0)
    assert info["player"] == 0
    assert env.learner_player == 0
    
    _, info = env.reset(learner_player_override=1)
    assert info["player"] == 1
    assert env.learner_player == 1
    
    env.close()

def test_v5b_legacy_agent():
    # Test that V5BModelAgent loads without error and prints deprecation warning
    spec = {"type": "v5b_legacy", "deck_key": "base_deck"}
    agent = create_opponent_agent(spec)
    assert isinstance(agent, V5BModelAgent)

@patch("src.env.pokemon_env.select_option")
@patch("src.env.pokemon_env.get_v6_observation")
@patch("src.env.pokemon_env.get_select_player")
def test_auto_stepping(mock_select_player, mock_get_obs, mock_select_option):
    env = PokemonBattleEnv()
    # Mock battle_ptr
    env.battle_ptr = MagicMock()
    env.learner_player = 0
    env.opponent_player = 1
    env.current_player = 0
    
    # opponent's turn, then learner's turn
    mock_select_player.side_effect = [1, 0]
    mock_select_option.return_value = 0
    
    env._auto_step_opponent()
    
    assert mock_select_option.call_count == 1
    assert mock_select_player.call_count == 2

# To test vec env properly we would need native binaries loaded in subprocesses
# Here we just make sure it initializes
@patch("src.env.vec_env.mp.Process")
@patch("src.env.vec_env.mp.Pipe")
def test_vector_env(mock_pipe, mock_process):
    mock_pipe.return_value = (MagicMock(), MagicMock())
    vec_env = SubprocVectorBattleEnv(num_envs=2)
    assert vec_env.num_envs == 2
    vec_env.close()
