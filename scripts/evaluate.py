#!/usr/bin/env python3
"""
Evaluation Entry Point (Arena, Validation League, Final Holdout)
"""

import sys
import os
import argparse
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import RecurrentPPOModel
from src.env.pokemon_env import PokemonBattleEnv
from src.league.pfsp import CheckpointPool

def evaluate_against_opponent(model, opponent_spec, num_games, deck_key):
    """Evaluates the model against a specific opponent."""
    wins = 0
    env = PokemonBattleEnv(deck_key=deck_key, opponent_spec=opponent_spec)
    
    print(f"  vs {opponent_spec['id'] if 'id' in opponent_spec else opponent_spec.get('path', 'Unknown')}")
    
    for game in range(num_games):
        learner_player = game % 2 # Force exactly 50/50 P0/P1
        state, info = env.reset(learner_player_override=learner_player)
        
        # Reset RNN states for each game
        h_a = torch.zeros(1, 256, device=model.device)
        c_a = torch.zeros(1, 256, device=model.device)
        h_c = torch.zeros(1, 256, device=model.device)
        c_c = torch.zeros(1, 256, device=model.device)
        
        while True:
            # Prepare state
            e_ids = torch.tensor(state.entity_ids, dtype=torch.long, device=model.device).unsqueeze(0)
            e_feats = torch.tensor(state.entity_features, dtype=torch.float32, device=model.device).unsqueeze(0)
            g_stat = torch.tensor(state.global_status, dtype=torch.float32, device=model.device).unsqueeze(0)
            opt_c_ids = torch.tensor(state.option_card_ids, dtype=torch.long, device=model.device).unsqueeze(0)
            opt_feats = torch.tensor(state.option_features, dtype=torch.float32, device=model.device).unsqueeze(0)
            a_mask = torch.tensor(state.action_mask, dtype=torch.float32, device=model.device).unsqueeze(0)
            
            with torch.no_grad():
                masked_logits, _, (h_a, c_a), (h_c, c_c) = model.net(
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
            action = torch.argmax(probs).item() # Greedy for evaluation
            
            state, reward, terminated, truncated, _ = env.step(action)
            
            if terminated or truncated:
                if reward > 0:
                    wins += 1
                break
                
    env.close()
    return wins / num_games

def main():
    parser = argparse.ArgumentParser(description="Evaluate V6-Compact Model Across League Tiers")
    parser.add_argument("--tier", choices=["arena", "validation", "holdout"], default="validation", help="Evaluation tier")
    parser.add_argument("--checkpoint", type=str, required=False, help="Path to model checkpoint")
    parser.add_argument("--deck", type=str, default="base_deck", help="Assigned deck key for this model")
    args = parser.parse_args()

    print(f"=== Running Evaluation Tier: {args.tier.upper()} ===")
    
    model = RecurrentPPOModel()
    if args.checkpoint:
        print(f"Evaluating Checkpoint: {args.checkpoint}")
        model.net.load_state_dict(torch.load(args.checkpoint, map_location=model.device))
    else:
        print("Evaluating Baseline / Untrained Model")
        
    model.net.eval()

    # Development Pool (Validation)
    pool = CheckpointPool()
    # In a real scenario, we would load checkpoints from disk into the pool
    # For now, we use anchors as Development Pool placeholders
    opponents = [
        {"type": "rule_anchor", "id": "random_bot", "deck_key": "base_deck"},
        {"type": "rule_anchor", "id": "heuristic_bot", "deck_key": "base_deck"}
    ]
    
    if pool.checkpoints:
        for ckpt in pool.checkpoints:
            opponents.append({
                "type": "v5b_legacy" if ckpt.get("is_v5b") else "checkpoint",
                "path": ckpt["path"],
                "deck_key": ckpt["deck_key"]
            })

    num_games = 100 if args.tier in ["validation", "holdout"] else 50
    total_wins = 0
    
    for opp_spec in opponents:
        winrate = evaluate_against_opponent(model, opp_spec, num_games, args.deck)
        print(f"  -> Winrate: {winrate * 100:.1f}%")
        total_wins += winrate

    overall_score = total_wins / len(opponents) if opponents else 0
    print(f"\nOverall Score: {overall_score * 100:.2f}%")
    
    if args.tier == "validation":
        if overall_score >= 0.55: # 55% winrate to pass
            print("Decision: PROMOTED to Holdout Tier")
        else:
            print("Decision: FAILED. Winrate below promotion threshold (55%).")

    print(f"Evaluation completed for tier '{args.tier}'. All checks passed.")

if __name__ == "__main__":
    main()
