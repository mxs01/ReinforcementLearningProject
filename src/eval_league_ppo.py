"""
@fileoverview: Deterministic evaluation for League-trained PPO MAIN agent checkpoint.

- Loads PPO checkpoint (local .pth)
- Uses official evaluation seeds from src/utils/seeds/evaluation_seeds.txt
- Evaluates deterministically (mu) vs BasicOpponent weak & strong
- Computes: winrate, return, smoothness, lag-1 autocorr
- Saves JSON for aggregation
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

# gym env + opponent
import src.opponents.base  # noqa: F401 (registration side-effects)
from hockey.hockey_env import gym, BasicOpponent

from agents import init_agent


DEFAULT_SEED_FILE = "/home/mayer/RL/ReinforcementLearningProject/src/utils/seeds/evaluation_seeds.txt"


def load_evaluation_seeds(seed_file: Path) -> List[int]:
    if not seed_file.exists():
        raise FileNotFoundError(f"Seed file not found: {seed_file}")
    seeds: List[int] = []
    for line in seed_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        seeds.append(int(line))
    if len(seeds) == 0:
        raise ValueError(f"No seeds found in: {seed_file}")
    return seeds


def lag1_autocorr_mean_over_dims(actions: np.ndarray) -> float:
    """
    actions: [T, act_dim] in env-action space
    returns mean lag-1 autocorr across dims (NaNs ignored)
    """
    if actions.shape[0] < 2:
        return float("nan")
    T, D = actions.shape
    corrs = np.full((D,), np.nan, dtype=np.float32)
    for d in range(D):
        a = actions[:, d]
        x, y = a[:-1], a[1:]
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            corrs[d] = np.nan
        else:
            corrs[d] = np.corrcoef(x, y)[0, 1]
    if np.all(np.isnan(corrs)):
        return float("nan")
    return float(np.nanmean(corrs))


@torch.no_grad()
def evaluate_basic_opponent(
    agent,
    opponent_weak: bool,
    n_episodes: int,
    seeds: List[int],
) -> Dict[str, Any]:
    """
    Deterministic evaluation (mu policy) vs BasicOpponent weak/strong.
    """
    env = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=bool(opponent_weak))
    env.unwrapped.opponent = BasicOpponent(weak=bool(opponent_weak))

    # IMPORTANT: deterministic action selection
    agent._set_model_to_eval()

    returns: List[float] = []
    winners: List[int] = []
    autocorrs: List[float] = []

    smoothness_sum = 0.0
    smoothness_count = 0  # number of diffs (T-1 per episode)

    total_steps = 0

    try:
        for ep in range(int(n_episodes)):
            seed = int(seeds[ep % len(seeds)])
            obs, _info = env.reset(seed=seed)

            ep_ret = 0.0
            ep_actions: List[np.ndarray] = []
            a_prev: Optional[np.ndarray] = None

            while True:
                a = agent.select_action(obs)  # deterministic (mu) in your PPO agent
                a = np.asarray(a, dtype=np.float32).reshape(-1)

                if a_prev is not None:
                    smoothness_sum += float(np.linalg.norm(a - a_prev))
                    smoothness_count += 1
                a_prev = a

                ep_actions.append(a)
                total_steps += 1

                obs, r, terminated, truncated, info = env.step(a)
                ep_ret += float(r)

                if terminated or truncated:
                    returns.append(ep_ret)
                    winners.append(int(info.get("winner", -999)))

                    acts = np.stack(ep_actions, axis=0) if len(ep_actions) else np.zeros((0, a.shape[0]), np.float32)
                    autocorrs.append(lag1_autocorr_mean_over_dims(acts))
                    break

        rets = np.array(returns, dtype=np.float32)
        wins = np.array(winners, dtype=np.int32)
        acs = np.array(autocorrs, dtype=np.float32)

        return {
            "opponent": "weak" if opponent_weak else "strong",
            "episodes": int(n_episodes),
            "win_ratio": float(np.mean(wins == 1)) if len(wins) else 0.0,
            "draw_ratio": float(np.mean(wins == 0)) if len(wins) else 0.0,
            "loss_ratio": float(np.mean(wins == -1)) if len(wins) else 0.0,
            "return_mean": float(np.mean(rets)) if len(rets) else 0.0,
            "return_std": float(np.std(rets)) if len(rets) else 0.0,
            "smoothness_mean": float(smoothness_sum / max(1, smoothness_count)),
            "autocorr_lag1_mean": float(np.nanmean(acs)) if len(acs) else float("nan"),
            "autocorr_lag1_std": float(np.nanstd(acs)) if len(acs) else float("nan"),
            "total_steps": int(total_steps),
            "smoothness_count": int(smoothness_count),
        }

    finally:
        try:
            env.close()
        except Exception:
            pass
        agent._set_model_to_train()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True, help="Path to league PPO checkpoint .pth")
    p.add_argument("--episodes", type=int, default=500, help="Episodes per opponent (200-500 recommended)")
    p.add_argument("--seed_file", type=str, default=DEFAULT_SEED_FILE, help="evaluation_seeds.txt path")
    p.add_argument("--out", type=str, default="", help="Output JSON path (default: checkpoint + .metrics.json)")
    p.add_argument("--device", type=str, default="", help="Optional force device: cpu/cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    seeds = load_evaluation_seeds(Path(args.seed_file))
    logging.info(f"[EVAL] loaded {len(seeds)} seeds from {args.seed_file}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu")

    agent_config = ckpt.get("agent_config", None)
    if agent_config is None:
        raise ValueError("Checkpoint missing 'agent_config'.")

    # optional device override
    if args.device:
        try:
            setattr(agent_config, "device", str(args.device))
        except Exception:
            pass

    # shape env for init (same pattern as your other script)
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

    # your PPO agent has local checkpoint loader
    agent.load_checkpoint_local(str(ckpt_path))

    weak = evaluate_basic_opponent(agent, opponent_weak=True, n_episodes=int(args.episodes), seeds=seeds)
    strong = evaluate_basic_opponent(agent, opponent_weak=False, n_episodes=int(args.episodes), seeds=seeds)

    out = {
        "checkpoint": str(ckpt_path),
        "step": int(ckpt.get("step", -1)),
        "episodes_per_opponent": int(args.episodes),
        "seed_file": str(args.seed_file),
        "n_seeds": len(seeds),
        "weak": weak,
        "strong": strong,
        # useful metadata
        "agent_noise_type": getattr(agent_config, "noise_type", None),
        "agent_noise_scale": float(getattr(agent_config, "noise_scale", 0.0)),
        "use_tanh_squash": bool(getattr(agent_config, "use_tanh_squash", False)),
    }

    out_path = Path(args.out) if args.out else ckpt_path.with_suffix(".metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    logging.info(f"[EVAL] wrote: {out_path}")
    logging.info(f"[EVAL] weak  win={weak['win_ratio']:.3f} ret={weak['return_mean']:.2f} smooth={weak['smoothness_mean']:.4f} ac1={weak['autocorr_lag1_mean']:.3f}")
    logging.info(f"[EVAL] strong win={strong['win_ratio']:.3f} ret={strong['return_mean']:.2f} smooth={strong['smoothness_mean']:.4f} ac1={strong['autocorr_lag1_mean']:.3f}")


if __name__ == "__main__":
    main()