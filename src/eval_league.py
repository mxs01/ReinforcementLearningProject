"""
@fileoverview: Comprehensive evaluation script for league-trained agents.
@description: Evaluates a league-trained agent against multiple opponents
              (weak, strong, and optionally a custom trained opponent) using
              20,000 unseen seeds from evaluation_seeds.txt to verify
              generalization on data the agent never encountered during training.
"""

import logging
import os
import sys

import numpy as np
import torch
import wandb

from agents import init_agent
from agents.base import AbstractAgent
from configs import AgentConfig
from configs.agents import Checkpoint
from league.evaluation.baseline_evaluator import BaselineEvaluator
from league.evaluation.base import EvaluationResult
from opponents.utils import load_opponent_model
from utils.constants import ENTITY_NAME, PROJECT_NAME
from utils.custom_parser import EvalCLIParser
from utils.logger import setup_logger
from utils.wb import download_model_artifact

# Load the large evaluation seed set (20,000 seeds) that is disjoint
# from training seeds, ensuring we test on truly unseen scenarios.
from pathlib import Path

SEEDS_DIR = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "utils", "seeds")))
LARGE_EVAL_SEEDS = np.loadtxt(SEEDS_DIR / "evaluation_seeds.txt", dtype=np.uint32).astype(np.uint32).tolist()


def load_agent_from_checkpoint(config) -> AbstractAgent:
    """Load an agent from a W&B checkpoint.

    Args:
        config: Parsed EvalConfig with run_path, tag, agent_filename.

    Returns:
        Initialized agent with loaded checkpoint weights.
    """
    logging.info(f"Downloading model from run_path: {config.run_path}")
    artifact_dir = download_model_artifact(
        artifact_name=config.agent_filename,
        run_path=config.run_path,
        tag=config.tag,
    )
    checkpoint_dict = torch.load(
        os.path.join(artifact_dir, f"{config.agent_filename}.pth"),
        weights_only=False,
        map_location=torch.device("cpu"),
    )

    checkpoint_dict.pop("step", None)

    state_dict = checkpoint_dict.get("networks_state_dict", None)
    if not state_dict:
        raise ValueError("No model state dicts found in the checkpoint.")

    agent_config: AgentConfig = checkpoint_dict.get("agent_config", None)
    if not agent_config:
        raise ValueError("No agent_config found in the checkpoint.")

    # Handle backwards compatibility: older checkpoints may lack obs_normalizer_state
    if "obs_normalizer_state" not in checkpoint_dict:
        checkpoint_dict["obs_normalizer_state"] = None

    checkpoint = Checkpoint(**checkpoint_dict)

    action_dim = checkpoint_dict.pop("action_dim", None)
    state_dim = checkpoint_dict.pop("state_dim", None)

    if action_dim is None:
        raise ValueError("No action_dim found in the checkpoint.")
    if state_dim is None:
        raise ValueError("No state_dim found in the checkpoint.")

    logging.info(f"State dim: {state_dim} | Action dim: {action_dim}")

    agent = init_agent(
        agent_config=agent_config,
        state_dim=state_dim,
        action_dim=action_dim,
        train_env=None,
        eval_env=None,
    )

    agent.load_checkpoint(checkpoint=checkpoint)
    return agent


def print_results_table(results: list[EvaluationResult], num_episodes: int) -> None:
    """Print a formatted results table to stdout.

    Args:
        results: List of EvaluationResult objects from each opponent.
        num_episodes: Number of episodes per opponent.
    """
    header = (
        f"\n{'=' * 95}\n"
        f"  League Agent Evaluation Results ({num_episodes} episodes per opponent)\n"
        f"{'=' * 95}"
    )
    print(header)
    print(
        f"  {'Opponent':<16} | {'Win Rate':>9} | {'Draw Rate':>10} | {'Loss Rate':>10} | "
        f"{'Avg Reward':>11} | {'Std':>7} | {'Consistency':>12}"
    )
    print(f"  {'-' * 16}-+-{'-' * 9}-+-{'-' * 10}-+-{'-' * 10}-+-{'-' * 11}-+-{'-' * 7}-+-{'-' * 12}")

    for r in results:
        consistency = 1.0 - abs(r.win_rate_first_half - r.win_rate_second_half)
        print(
            f"  {r.opponent_name:<16} | {r.win_rate:>8.1%} | {r.draw_rate:>9.1%} | {r.loss_rate:>9.1%} | "
            f"  {r.avg_score_diff:>+8.2f} | {r.score_std:>6.2f} | {consistency:>11.2f}"
        )

    print(f"{'=' * 95}\n")

    # Aggregate summary
    win_rates = [r.win_rate for r in results]
    win_rates_for_mean = [max(0.01, wr) for wr in win_rates]
    geo_mean = float(np.exp(np.mean(np.log(win_rates_for_mean))))
    min_wr = min(win_rates)

    print(f"  Geometric Mean Win Rate: {geo_mean:.1%}")
    print(f"  Worst-Case Win Rate:     {min_wr:.1%}")
    print()


def main() -> None:
    """Main evaluation logic for league-trained agents."""

    run_path_provided = "--run_path" in sys.argv

    if not run_path_provided:
        raise ValueError(
            "You must provide --run_path to load a checkpoint from W&B.\n"
            "Usage: python eval_league.py --run_path <wandb_run_id> [--tag best] [--agent_filename agent]"
        )

    config = EvalCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)

    num_episodes = len(LARGE_EVAL_SEEDS)
    logging.info(f"Using {num_episodes} unseen evaluation seeds for robust generalization testing.")

    # Load agent from checkpoint
    agent = load_agent_from_checkpoint(config)

    # Evaluate against weak baseline
    logging.info("Evaluating against WEAK BasicOpponent...")
    weak_evaluator = BaselineEvaluator(
        weak_opponent=True,
        opponent_name="weak",
        num_episodes=num_episodes,
    )
    weak_result = weak_evaluator.evaluate(agent)
    weak_evaluator.close()
    logging.info(f"  Weak: Win={weak_result.win_rate:.1%} Draw={weak_result.draw_rate:.1%} Loss={weak_result.loss_rate:.1%}")

    # Evaluate against strong baseline
    logging.info("Evaluating against STRONG BasicOpponent...")
    strong_evaluator = BaselineEvaluator(
        weak_opponent=False,
        opponent_name="strong",
        num_episodes=num_episodes,
    )
    strong_result = strong_evaluator.evaluate(agent)
    strong_evaluator.close()
    logging.info(f"  Strong: Win={strong_result.win_rate:.1%} Draw={strong_result.draw_rate:.1%} Loss={strong_result.loss_rate:.1%}")

    results = [weak_result, strong_result]

    # Optionally evaluate against a custom trained opponent
    if config.apply_custom_opponent:
        logging.info(f"Evaluating against CUSTOM opponent ({config.opponent_model_filename})...")
        custom_env = load_opponent_model(
            model_filename=config.opponent_model_filename,
            apply_custom_opponent=True,
        )
        # For custom opponents we use the BaselineEvaluator pattern but need
        # to create one manually since load_opponent_model returns a gym.Env
        # that already wraps the opponent (HockeyEnv_TrainedOpponent).
        custom_outcomes = []
        custom_rewards = []
        custom_lengths = []

        agent._set_model_to_eval()

        for _ in range(num_episodes):
            state, _ = custom_env.reset()
            done = False
            total_reward = 0.0
            steps = 0
            info = {}

            while not done:
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, info = custom_env.step(action)
                done = terminated or truncated
                total_reward += reward
                state = next_state
                steps += 1

            winner = info.get("winner", 0)
            if winner == 1:
                custom_outcomes.append("win")
            elif winner == -1:
                custom_outcomes.append("loss")
            else:
                custom_outcomes.append("draw")

            custom_rewards.append(total_reward)
            custom_lengths.append(steps)

        custom_env.close()

        wins = custom_outcomes.count("win")
        draws = custom_outcomes.count("draw")
        losses = custom_outcomes.count("loss")
        half = num_episodes // 2

        opponent_label = config.opponent_model_filename.replace(".pth", "")
        custom_result = EvaluationResult(
            opponent_name=f"custom ({opponent_label})",
            win_rate=wins / num_episodes,
            draw_rate=draws / num_episodes,
            loss_rate=losses / num_episodes,
            avg_score_diff=float(np.mean(custom_rewards)),
            avg_episode_length=float(np.mean(custom_lengths)),
            total_games=num_episodes,
            score_std=float(np.std(custom_rewards)),
            win_rate_first_half=custom_outcomes[:half].count("win") / half if half > 0 else 0.0,
            win_rate_second_half=custom_outcomes[half:].count("win") / (num_episodes - half) if (num_episodes - half) > 0 else 0.0,
        )
        results.append(custom_result)
        logging.info(f"  Custom: Win={custom_result.win_rate:.1%} Draw={custom_result.draw_rate:.1%} Loss={custom_result.loss_rate:.1%}")

    # Print formatted results table
    print_results_table(results, num_episodes)


if __name__ == "__main__":
    # No W&B logging during manual evaluation
    with wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        mode="disabled",
        job_type="league_evaluation",
    ):
        main()
