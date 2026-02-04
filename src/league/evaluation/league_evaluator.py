"""
@fileoverview: League evaluator for baseline evaluation using Hockey-One-v0.
@module: league.evaluation.league_evaluator
@description: Evaluates agents against fixed baselines (Weak, Strong BasicOpponent)
              using Hockey-One-v0 which has built-in opponents.
              This provides stationary performance metrics despite non-stationary training.
"""

from typing import Optional
import numpy as np

from agents.base import AbstractAgent
from league.evaluation.baseline_evaluator import BaselineEvaluator
from league.evaluation.base import EvaluationResult


class LeagueEvaluator:
    """Composite evaluator that runs evaluation against weak and strong baselines."""

    def __init__(
        self,
        num_episodes_per_opponent: int = 50,
        include_exploiter: bool = False,
        exploiter: Optional[AbstractAgent] = None,
    ) -> None:
        """Initialize league evaluator with built-in baselines.

        Uses Hockey-One-v0 environment with weak_opponent=True/False.

        Args:
            num_episodes_per_opponent: Episodes per baseline
            include_exploiter: Whether to also evaluate against current exploiter
            exploiter: Current main exploiter (tests robustness against learned weaknesses)
        """
        self._num_episodes = num_episodes_per_opponent

        # Erstelle Evaluatoren für die eingebauten Baselines
        self._weak_evaluator = BaselineEvaluator(
            weak_opponent=True,
            opponent_name="weak",
            num_episodes=num_episodes_per_opponent,
        )
        self._strong_evaluator = BaselineEvaluator(
            weak_opponent=False,
            opponent_name="strong",
            num_episodes=num_episodes_per_opponent,
        )

        self._exploiter = exploiter
        self._include_exploiter = include_exploiter
        self._exploiter_env = None

    def update_exploiter(self, exploiter: AbstractAgent) -> None:
        """Update the exploiter reference (after reset to main weights)."""
        self._exploiter = exploiter

    def _evaluate_against_exploiter(self, agent: AbstractAgent) -> Optional[EvaluationResult]:
        """Evaluate against the current exploiter if available."""
        if self._exploiter is None or not self._include_exploiter:
            return None

        from hockey.hockey_env import HockeyEnv

        # Direkte Instanziierung statt gym.make() - gibt direkten Zugriff auf
        # benutzerdefinierte Methoden wie obs_agent_two() ohne .unwrapped
        if self._exploiter_env is None:
            self._exploiter_env = HockeyEnv()

        outcomes = []
        rewards = []
        episode_lengths = []

        agent._set_model_to_eval()
        self._exploiter._set_model_to_eval()

        for _ in range(self._num_episodes):
            state, _ = self._exploiter_env.reset()
            done = False
            total_reward = 0.0
            steps = 0

            while not done:
                obs_agent = state
                obs_exploiter = self._exploiter_env.obs_agent_two()

                action_agent = agent.select_action(obs_agent)
                action_exploiter = self._exploiter.select_action(obs_exploiter)

                combined_action = np.hstack([action_agent, action_exploiter])
                next_state, reward, terminated, truncated, info = self._exploiter_env.step(combined_action)

                done = terminated or truncated
                total_reward += reward
                state = next_state
                steps += 1

            winner = info.get("winner", 0)
            if winner == 1:
                outcomes.append("win")
            elif winner == -1:
                outcomes.append("loss")
            else:
                outcomes.append("draw")

            rewards.append(total_reward)
            episode_lengths.append(steps)

        wins = outcomes.count("win")
        draws = outcomes.count("draw")
        losses = outcomes.count("loss")
        half = self._num_episodes // 2

        return EvaluationResult(
            opponent_name="exploiter",
            win_rate=wins / self._num_episodes,
            draw_rate=draws / self._num_episodes,
            loss_rate=losses / self._num_episodes,
            avg_score_diff=float(np.mean(rewards)),
            avg_episode_length=float(np.mean(episode_lengths)),
            total_games=self._num_episodes,
            score_std=float(np.std(rewards)),
            win_rate_first_half=outcomes[:half].count("win") / half if half > 0 else 0.0,
            win_rate_second_half=outcomes[half:].count("win") / (self._num_episodes - half) if (self._num_episodes - half) > 0 else 0.0,
        )

    def evaluate_all(self, agent: AbstractAgent, step: int = 0) -> dict:
        """Evaluate against all baselines and return W&B-ready metrics.

        Args:
            agent: Agent to evaluate
            step: Current training step (for logging)

        Returns:
            Dictionary of metrics ready for wandb.log()
        """
        all_metrics = {"eval/step": step}
        results = []

        # Evaluate against weak baseline
        weak_result = self._weak_evaluator.evaluate(agent)
        all_metrics.update(weak_result.to_dict(prefix="eval"))
        results.append(weak_result)

        # Evaluate against strong baseline
        strong_result = self._strong_evaluator.evaluate(agent)
        all_metrics.update(strong_result.to_dict(prefix="eval"))
        results.append(strong_result)

        # Evaluate against exploiter if available
        exploiter_result = self._evaluate_against_exploiter(agent)
        if exploiter_result is not None:
            all_metrics.update(exploiter_result.to_dict(prefix="eval"))
            results.append(exploiter_result)

        # Compute aggregate metrics
        win_rates = [r.win_rate for r in results]

        # Nash-inspired aggregate: geometric mean of win rates (penalizes weaknesses)
        win_rates_for_mean = [max(0.01, wr) for wr in win_rates]  # Avoid log(0)
        all_metrics["eval/geometric_mean_win_rate"] = float(np.exp(np.mean(np.log(win_rates_for_mean))))

        # Worst-case performance (robustness metric)
        all_metrics["eval/min_win_rate"] = min(win_rates) if win_rates else 0.0

        return all_metrics

    def close(self) -> None:
        """Clean up environments."""
        self._weak_evaluator.close()
        self._strong_evaluator.close()
        if self._exploiter_env is not None:
            self._exploiter_env.close()
