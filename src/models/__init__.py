"""
Neural Network Models Package (Compact Recurrent PPO - 256 LSTM Units, ~4.8M Params)
"""
from .recurrent_ppo import RecurrentPPOModel, CompactActorCritic

__all__ = ["RecurrentPPOModel", "CompactActorCritic"]
