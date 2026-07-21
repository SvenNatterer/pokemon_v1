#!/usr/bin/env python3
"""
Train Entry Point - Recurrent PPO Training Loop with Native C++ Engine
"""

import sys
import os
import time
import argparse
import numpy as np
import torch

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import RecurrentPPOModel
from src.env import PokemonBattleEnv
from src.training import RecurrentRolloutBuffer, PPOTrainer
from src.league.pfsp import PFSPSampler, CheckpointPool


def main():
    parser = argparse.ArgumentParser(description="Train V6-Compact Pokémon TCG AI Agent")
    parser.add_argument("--num-episodes", type=int, default=10, help="Number of training episodes")
    parser.add_argument("--rollout-steps", type=int, default=128, help="Rollout steps per PPO update")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--deck", type=str, default="base_deck", help="Assigned deck key for this model")
    parser.add_argument("--use-wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-run-name", type=str, default=None, help="Custom WandB run name")
    args = parser.parse_args()

    print("=== Launching V6-Compact Training Loop ===")
    print(f"Episodes: {args.num_episodes}")
    print(f"Rollout Steps per Update: {args.rollout_steps}")
    print(f"Learning Rate: {args.lr}")
    print(f"Assigned Deck: {args.deck}")
    print(f"WandB Logging: {'ENABLED (project: pokemon_kaggle)' if args.use_wandb else 'DISABLED'}")

    if args.use_wandb:
        if not HAS_WANDB:
            print("Warning: --use-wandb specified but 'wandb' module is not installed.")
        else:
            wandb_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "docs", "wandb"))
            os.makedirs(wandb_dir, exist_ok=True)
            run_name = args.wandb_run_name or f"v6_compact_{args.deck}"
            wandb.init(
                project="pokemon_kaggle",
                name=run_name,
                dir=wandb_dir,
                config={
                    "num_episodes": args.num_episodes,
                    "rollout_steps": args.rollout_steps,
                    "lr": args.lr,
                    "deck": args.deck,
                }
            )

    # Initialize Pool & Sampler
    pool = CheckpointPool()
    sampler = PFSPSampler(pool)
    
    # Initialize Model, Buffer & Trainer
    model = RecurrentPPOModel()
    buffer = RecurrentRolloutBuffer(capacity=args.rollout_steps)
    trainer = PPOTrainer(model=model, lr=args.lr)

    print(f"Model Parameter Count: {model.count_parameters():,}")
    print("Native Engine: LOADED AND READY.\n")

    for ep in range(1, args.num_episodes + 1):
        ep_start_time = time.time()
        opponent_spec = sampler.sample_opponent()
        # Init Env with deck and opponent
        env = PokemonBattleEnv(deck_key=args.deck, opponent_spec=opponent_spec)
        
        state, info = env.reset()
        ep_reward = 0.0
        step_count = 0
        h_a = torch.zeros(1, 256, device=model.device)
        c_a = torch.zeros(1, 256, device=model.device)
        h_c = torch.zeros(1, 256, device=model.device)
        c_c = torch.zeros(1, 256, device=model.device)
        metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        while True:
            # Convert state tensors to PyTorch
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

            # Sample action
            probs = torch.softmax(masked_logits[0], dim=-1)
            dist = torch.distributions.Categorical(probs=probs)
            action = dist.sample().item()
            log_prob = dist.log_prob(torch.tensor(action, device=model.device)).item()

            # Env Step
            next_state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            step_count += 1
            done = terminated or truncated

            # Add transition to buffer
            buffer.add(
                state=state,
                action=action,
                log_prob=log_prob,
                reward=reward,
                value=value.item(),
                done=done
            )

            state = next_state

            if done or len(buffer) >= args.rollout_steps:
                last_val = 0.0 if done else value.item()
                metrics = trainer.train_on_buffer(buffer, last_value=last_val)
                buffer.reset()
                h_a.zero_()
                c_a.zero_()
                h_c.zero_()
                c_c.zero_()

            if done:
                break

        ep_duration = max(time.time() - ep_start_time, 1e-5)
        fps = step_count / ep_duration

        print(f"Episode {ep:02d}/{args.num_episodes:02d} | Steps: {step_count:03d} | FPS: {fps:.1f} | Reward: {ep_reward:+.2f} | Policy Loss: {metrics['policy_loss']:.4f} | Value Loss: {metrics['value_loss']:.4f}")

        if args.use_wandb and HAS_WANDB and wandb.run is not None:
            wandb.log({
                "episode": ep,
                "reward": ep_reward,
                "steps": step_count,
                "fps": fps,
                "policy_loss": metrics.get("policy_loss", 0.0),
                "value_loss": metrics.get("value_loss", 0.0),
                "entropy": metrics.get("entropy", 0.0),
                "opponent_type": opponent_spec.get("type", "unknown"),
                "opponent_id": str(opponent_spec.get("id", opponent_spec.get("path", "unknown"))),
            })

        env.close()

        # Save checkpoint periodically
        if ep % max(1, args.num_episodes // 10) == 0:
            os.makedirs("checkpoints", exist_ok=True)
            ckpt_path = f"checkpoints/checkpoint_{args.deck}_ep{ep}.pt"
            torch.save(model.net.state_dict(), ckpt_path)
            pool.add_checkpoint(ckpt_path, ep, deck_key=args.deck)

    if args.use_wandb and HAS_WANDB and wandb.run is not None:
        wandb.finish()

    print("\n=== Training Completed Successfully ===")


if __name__ == "__main__":
    main()

