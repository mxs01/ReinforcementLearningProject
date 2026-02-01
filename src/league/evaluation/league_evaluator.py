"""
@fileoverview: Baseline evaluator for league-based training against fixed opponents.
@module: league.evaluation.baseline_evaluator
@description: Evaluates agents against fixed baselines (Weak, Strong, Exploiter)
              to provide stationary performance metrics despite non-stationary training.
"""

from typing import Optional
import numpy as np
from hockey.hockey_env import HockeyEnv

from src.agents.base import AbstractAgent
from src.league.evaluation.base import Evaluator


class LeagueEvaluator:
    """Composite evaluator that runs evaluation against multiple baselines."""

    def __init__(
        self,
        env: HockeyEnv,
        weak_opponent: AbstractAgent,
        strong_opponent: AbstractAgent,
        main_exploiter: Optional[AbstractAgent] = None,
        num_episodes_per_opponent: int = 50,
    ) -> None:
        """Initialize league evaluator with multiple baselines.

        Args:
            env: Hockey environment
            weak_opponent: Weak baseline (should always beat eventually)
            strong_opponent: Strong baseline (target to beat)
            main_exploiter: Current main exploiter (tests robustness)
            num_episodes_per_opponent: Episodes per baseline
        """
        self._evaluators = [
            Evaluator(env, weak_opponent, "weak", num_episodes_per_opponent),
            Evaluator(env, strong_opponent, "strong", num_episodes_per_opponent),
        ]

        if main_exploiter is not None:
            self._evaluators.append(Evaluator(env, main_exploiter, "exploiter", num_episodes_per_opponent))

        self._env = env

    def update_exploiter(self, exploiter: AbstractAgent) -> None:
        """Update the exploiter reference (after reset to main weights)."""
        # Find and update exploiter evaluator
        for i, evaluator in enumerate(self._evaluators):
            if evaluator._opponent_name == "exploiter":
                self._evaluators[i] = Evaluator(self._env, exploiter, "exploiter", evaluator._num_episodes)
                return

    def evaluate_all(self, agent: AbstractAgent, step: int = 0) -> dict:
        """Evaluate against all baselines and return W&B-ready metrics.

        Args:
            agent: Agent to evaluate
            step: Current training step (for logging)

        Returns:
            Dictionary of metrics ready for wandb.log()
        """
        all_metrics = {"eval/step": step}

        for evaluator in self._evaluators:
            result = evaluator.evaluate(agent)
            all_metrics.update(result.to_dict(prefix="eval"))

        # Compute aggregate metrics
        win_rates = [
            r.win_rate
            for evaluator in self._evaluators
            # Re-evaluate is expensive, cache if needed
            if (r := evaluator.evaluate(agent))
        ]

        # Nash-inspired aggregate: geometric mean of win rates (penalizes weaknesses)
        win_rates_for_mean = [max(0.01, wr) for wr in win_rates]  # Avoid log(0)
        all_metrics["eval/geometric_mean_win_rate"] = np.exp(np.mean(np.log(win_rates_for_mean)))

        # Worst-case performance (robustness metric)
        all_metrics["eval/min_win_rate"] = min(win_rates) if win_rates else 0.0

        return all_metrics
