"""
Deterministic PPO evaluation with official evaluation_seeds.txt.
Computes:
- Winrate
- Return mean/std
- Action smoothness
- Lag-1 autocorrelation
Saves JSON for aggregation.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import torch

import src.opponents.base  # register envs
from hockey.hockey_env import gym, BasicOpponent
from agents import init_agent


# -------------------------------------------------------
# Load official evaluation seeds
# -------------------------------------------------------

def load_evaluation_seeds(seed_file: Path) -> List[int]:
    if not seed_file.exists():
        raise FileNotFoundError(f"Seed file not found: {seed_file}")

    with open(seed_file, "r") as f:
        seeds = [int(line.strip()) for line in f if line.strip()]

    if len(seeds) == 0:
        raise ValueError("No seeds found in evaluation_seeds.txt")

    return seeds


# -------------------------------------------------------
# Metrics
# -------------------------------------------------------

def lag1_autocorr(actions: np.ndarray) -> float:
    if actions.shape[0] < 2:
        return float("nan")

    T, D = actions.shape
    corrs = []

    for d in range(D):
        a = actions[:, d]
        x = a[:-1]
        y = a[1:]
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            corrs.append(np.nan)
        else:
            corrs.append(np.corrcoef(x, y)[0, 1])

    corrs = np.array(corrs, dtype=np.float32)
    if np.all(np.isnan(corrs)):
        return float("nan")
    return float(np.nanmean(corrs))

def extract_winner(info: dict) -> int:
    """Robustly extract winner from info."""
    if info is None:
        return -999
    w = info.get("winner", -999)
    try:
        return int(w)
    except Exception:
        return -999


def winner_to_outcome(winner: int, assume_agent_is_player1: bool = True) -> int:
    """
    Maps env 'winner' to outcome from the agent perspective:
    +1 = agent win, 0 = draw, -1 = agent loss.
    """
    if winner not in (-1, 0, 1):
        return -999
    return winner if assume_agent_is_player1 else -winner

def extract_scores(info: dict):
    """Try to extract score info for debugging (if env provides it)."""
    if info is None:
        return None
    # Common key guesses across hockey env variants:
    for k in ["score", "scores", "goals", "goal", "player_scores", "final_score"]:
        if k in info:
            return info[k]
    return None

@torch.no_grad()
def evaluate(
    agent,
    opponent_weak: bool,
    n_episodes: int,
    seeds: List[int],
    assume_agent_is_player1: bool = True,
    debug_print_first_n: int = 0,
) -> Dict[str, Any]:

    env = gym.make(
        "Hockey-One-v0",
        disable_env_checker=True,
        weak_opponent=opponent_weak,
    )

    opp = getattr(env.unwrapped, "opponent", None)
    if opp is None:
        raise RuntimeError("Environment has no 'opponent' on env.unwrapped. Check env creation/wrappers.")

    agent._set_model_to_eval()

    returns = []
    outcomes = []   # from agent perspective: +1 win, 0 draw, -1 loss
    raw_winners = []  # raw env winner values for debugging
    autocorrs = []

    smoothness_sum = 0.0
    smoothness_count = 0

    for ep in range(n_episodes):
        seed = seeds[ep % len(seeds)]
        obs, _ = env.reset(seed=seed)

        ep_ret = 0.0
        ep_actions = []
        a_prev = None

        while True:
            action = agent.select_action(obs)  # deterministic (μ)
            action = np.asarray(action, dtype=np.float32).reshape(-1)

            if a_prev is not None:
                smoothness_sum += np.linalg.norm(action - a_prev)
                smoothness_count += 1

            a_prev = action
            ep_actions.append(action)

            obs, r, terminated, truncated, info = env.step(action)
            ep_ret += float(r)

            if terminated or truncated:
                w_raw = extract_winner(info)
                outcome = winner_to_outcome(w_raw, assume_agent_is_player1=assume_agent_is_player1)

                returns.append(ep_ret)
                raw_winners.append(w_raw)
                outcomes.append(outcome)

                acts = np.stack(ep_actions)
                autocorrs.append(lag1_autocorr(acts))

                if debug_print_first_n > 0 and ep < debug_print_first_n:
                    print(
                        f"[DEBUG ep={ep}] weak={opponent_weak} seed={seed} "
                        f"winner_raw={w_raw} outcome(agent)={outcome} return={ep_ret:.2f}"
                    )
                break

    returns = np.array(returns, dtype=np.float32)
    outcomes = np.array(outcomes, dtype=np.int32)
    raw_winners = np.array(raw_winners, dtype=np.int32)
    autocorrs = np.array(autocorrs, dtype=np.float32)

    # Handle unknown outcomes (-999) robustly:
    known_mask = outcomes != -999
    if np.any(known_mask):
        known_outcomes = outcomes[known_mask]
        win_ratio = float(np.mean(known_outcomes == 1))
        draw_ratio = float(np.mean(known_outcomes == 0))
        loss_ratio = float(np.mean(known_outcomes == -1))
        unknown_ratio = float(np.mean(~known_mask))
    else:
        win_ratio = float("nan")
        draw_ratio = float("nan")
        loss_ratio = float("nan")
        unknown_ratio = 1.0

    return {
        "win_ratio": win_ratio,
        "draw_ratio": draw_ratio,
        "loss_ratio": loss_ratio,
        "unknown_outcome_ratio": unknown_ratio,
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "smoothness_mean": float(smoothness_sum / max(1, smoothness_count)),
        "autocorr_lag1_mean": float(np.nanmean(autocorrs)),
        "autocorr_lag1_std": float(np.nanstd(autocorrs)),
        "winner_raw_counts": {
            "-1": int(np.sum(raw_winners == -1)),
            "0": int(np.sum(raw_winners == 0)),
            "1": int(np.sum(raw_winners == 1)),
            "other": int(np.sum(~np.isin(raw_winners, [-1, 0, 1]))),
        },
        "assume_agent_is_player1": bool(assume_agent_is_player1),
    }

# -------------------------------------------------------
# Main
# -------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed_file", type=str,
                        default="/home/mayer/RL/ReinforcementLearningProject/src/utils/seeds/evaluation_seeds.txt")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    seed_file = Path(args.seed_file)
    seeds = load_evaluation_seeds(seed_file)

    print(f"Loaded {len(seeds)} evaluation seeds from {seed_file}")

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    agent_config = ckpt["agent_config"]

    shape_env = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=True)
    obs_shape = shape_env.observation_space.shape
    act_dim = shape_env.action_space.shape[0]

    agent = init_agent(
        agent_config=agent_config,
        train_env=shape_env,
        eval_env=shape_env,
        state_dim=obs_shape,
        action_dim=(act_dim,),
    )
    agent.load_checkpoint_local(args.checkpoint)

    # Sanity check: run a tiny debug eval on 5 episodes with both assumptions
    # (Only prints; does not change final selection unless you decide to.)
    print("\n[Sanity] Checking winner mapping on 5 episodes (weak opponent)...")
    _ = evaluate(agent, True, 5, seeds, assume_agent_is_player1=True, debug_print_first_n=5)
    _ = evaluate(agent, True, 5, seeds, assume_agent_is_player1=False, debug_print_first_n=5)

    # Choose the assumption you believe is correct after looking at debug prints.
    # Typically, assume_agent_is_player1=True is correct if your agent is the controlled player.
    ASSUME_P1 = True

    weak_metrics = evaluate(agent, True, args.episodes, seeds, assume_agent_is_player1=ASSUME_P1)
    strong_metrics = evaluate(agent, False, args.episodes, seeds, assume_agent_is_player1=ASSUME_P1)

    result = {
        "checkpoint": args.checkpoint,
        "episodes": args.episodes,
        "seed_file": str(seed_file),
        "weak": weak_metrics,
        "strong": strong_metrics,
    }

    out_path = args.out if args.out else args.checkpoint.replace(".pth", ".metrics.json")

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Saved metrics to {out_path}")
    print("Weak WR:", weak_metrics["win_ratio"])
    print("Strong WR:", strong_metrics["win_ratio"])


if __name__ == "__main__":
    main()