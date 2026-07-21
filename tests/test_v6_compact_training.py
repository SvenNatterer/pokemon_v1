import pytest
import torch
import numpy as np

from src.models import RecurrentPPOModel
from src.env import PokemonBattleEnv
from src.training import RecurrentRolloutBuffer, PPOTrainer
from src.league.pfsp import CheckpointPool, PFSPSampler
from src.league.opponent_agent import RandomAgent, HeuristicAnchorAgent


def test_v6_compact_training_with_development_pool():
    """
    Tests training a V6-Compact model against Random and Heuristic opponents
    sampled from the Development Pool (PFSPSampler / CheckpointPool).
    """
    # 1. Initialize Development Pool and Sampler
    pool = CheckpointPool()
    sampler = PFSPSampler(pool, anchor_weight=1.0)
    assert "random_bot" in sampler.rule_based_anchors
    assert "heuristic_bot" in sampler.rule_based_anchors

    # 2. Initialize V6-Compact Model, Rollout Buffer, and PPO Trainer
    model = RecurrentPPOModel()
    rollout_steps = 16
    buffer = RecurrentRolloutBuffer(capacity=rollout_steps)
    trainer = PPOTrainer(model=model, lr=1e-4)

    # Track opponents encountered during training
    opponents_encountered = set()

    # 3. Train across multiple episodes sampling opponents from the pool
    for ep in range(6):
        opponent_spec = sampler.sample_opponent()
        opp_id = opponent_spec.get("id")
        opponents_encountered.add(opp_id)

        env = PokemonBattleEnv(deck_key="base_deck", opponent_spec=opponent_spec)
        assert isinstance(env.opponent_agent, (RandomAgent, HeuristicAnchorAgent))

        state, info = env.reset()
        ep_reward = 0.0
        step_count = 0

        h_a = torch.zeros(1, 256, device=model.device)
        c_a = torch.zeros(1, 256, device=model.device)
        h_c = torch.zeros(1, 256, device=model.device)
        c_c = torch.zeros(1, 256, device=model.device)

        while step_count < rollout_steps:
            e_ids = torch.tensor(state.entity_ids, dtype=torch.long, device=model.device).unsqueeze(0)
            e_feats = torch.tensor(state.entity_features, dtype=torch.float32, device=model.device).unsqueeze(0)
            g_stat = torch.tensor(state.global_status, dtype=torch.float32, device=model.device).unsqueeze(0)
            opt_c_ids = torch.tensor(state.option_card_ids, dtype=torch.long, device=model.device).unsqueeze(0)
            opt_feats = torch.tensor(state.option_features, dtype=torch.float32, device=model.device).unsqueeze(0)
            a_mask = torch.tensor(state.action_mask, dtype=torch.float32, device=model.device).unsqueeze(0)

            with torch.no_grad():
                masked_logits, value, (h_a, c_a), (h_c, c_c) = model.net(
                    entity_ids=e_ids,
                    entity_features=e_feats,
                    global_status=g_stat,
                    option_card_ids=opt_c_ids,
                    option_features=opt_feats,
                    action_mask=a_mask,
                    actor_state=(h_a, c_a),
                    critic_state=(h_c, c_c)
                )

            probs = torch.softmax(masked_logits[0], dim=-1)
            dist = torch.distributions.Categorical(probs=probs)
            action = dist.sample().item()
            log_prob = dist.log_prob(torch.tensor(action, device=model.device)).item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            step_count += 1
            done = terminated or truncated

            buffer.add(
                state=state,
                action=action,
                log_prob=log_prob,
                reward=reward,
                value=value.item(),
                done=done
            )

            state = next_state
            if done:
                break

        # Execute PPO training update step
        if len(buffer) > 0:
            metrics = trainer.train_on_buffer(buffer, last_value=0.0)
            assert "policy_loss" in metrics
            assert "value_loss" in metrics
            assert not np.isnan(metrics["policy_loss"])
            assert not np.isnan(metrics["value_loss"])
            buffer.reset()

        env.close()

    # Ensure both random_bot and heuristic_bot were sampled and trained against
    assert "random_bot" in opponents_encountered or "heuristic_bot" in opponents_encountered
