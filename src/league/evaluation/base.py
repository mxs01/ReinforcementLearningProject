"""
@fileoverview: This module defines the abstract base class for evaluators used in league-based training.
@module: league.evaluation.base
@description: This module contains the abstract base class for evaluators in a league setting. The evaluators are necessary, to evaluate the agents against fixed baselines, because multiple agents are changing and the performance of an agent is not stationary.
"""

from agents.base import AbstractAgent
from hockey.hockey_env import HockeyEnv
from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationResult:
    """Structured evaluation result for W&B logging."""

    opponent_name: str
    win_rate: float
    draw_rate: float
    loss_rate: float
    avg_score_diff: float
    avg_episode_length: float
    total_games: int
    # Additional metrics for non-stationarity analysis
    score_std: float
    win_rate_first_half: float
    win_rate_second_half: float

    def to_dict(self, prefix: str = "") -> dict:
        """Convert to dictionary for W&B logging."""
        p = f"{prefix}/" if prefix else ""
        return {
            f"{p}{self.opponent_name}/win_rate": self.win_rate,
            f"{p}{self.opponent_name}/draw_rate": self.draw_rate,
            f"{p}{self.opponent_name}/loss_rate": self.loss_rate,
            f"{p}{self.opponent_name}/avg_score_diff": self.avg_score_diff,
            f"{p}{self.opponent_name}/avg_episode_length": self.avg_episode_length,
            f"{p}{self.opponent_name}/score_std": self.score_std,
            f"{p}{self.opponent_name}/consistency": 1.0 - abs(self.win_rate_first_half - self.win_rate_second_half),
        }


class Evaluator:
    def __init__(
        self,
        env: HockeyEnv,
        opponent: AbstractAgent,
        opponent_name: str,
        num_episodes: int = 100,
        deterministic: bool = True,
    ) -> None:
        """Initialize baseline evaluator.

        Args:
            env: Hockey environment for evaluation
            opponent: Fixed baseline opponent agent
            opponent_name: Name for logging (e.g., "weak", "strong", "exploiter")
            num_episodes: Number of evaluation episodes
            deterministic: Whether to use deterministic actions
        """
        self._env = env
        self._opponent = opponent
        self._opponent_name = opponent_name
        self._num_episodes = num_episodes
        self._deterministic = deterministic

    def _determine_outcome(self, score_agent: float, score_opponent: float) -> str:
        if score_agent > score_opponent:
            return "win"
        elif score_agent < score_opponent:
            return "loss"
        return "draw"

    def _run_single_episode(self, agent: AbstractAgent) -> tuple[str, float, float, int]:
        """Run a single evaluation episode.

        Returns:
            tuple: (outcome, score_agent, score_opponent, episode_length)
        """
        import numpy as np

        state, _ = self._env.reset()
        done = False
        score_agent = 0.0
        score_opponent = 0.0
        steps = 0

        agent._set_model_to_eval()
        self._opponent._set_model_to_eval()

        while not done:
            obs_agent = state
            obs_opponent = self._env.obs_agent_two()

            if self._deterministic:
                action_agent = agent.select_action(obs_agent, deterministic=True)
                action_opponent = self._opponent.select_action(obs_opponent, deterministic=True)
            else:
                action_agent = agent.select_action(obs_agent)
                action_opponent = self._opponent.select_action(obs_opponent)

            combined_action = np.hstack([action_agent, action_opponent])
            next_state, reward, terminated, truncated, info = self._env.step(combined_action)

            done = terminated or truncated
            score_agent += reward
            score_opponent += self._env.get_reward_agent_two(self._env.get_info_agent_two())

            state = next_state
            steps += 1

        outcome = self._determine_outcome(score_agent, score_opponent)
        return outcome, score_agent, score_opponent, steps

    def evaluate(self, agent: AbstractAgent) -> EvaluationResult:
        """Evaluate agent against the baseline opponent.

        Args:
            agent: The agent to evaluate

        Returns:
            EvaluationResult with comprehensive metrics
        """
        import numpy as np

        outcomes = []
        score_diffs = []
        episode_lengths = []

        for _ in range(self._num_episodes):
            outcome, score_agent, score_opponent, steps = self._run_single_episode(agent)
            outcomes.append(outcome)
            score_diffs.append(score_agent - score_opponent)
            episode_lengths.append(steps)

        wins = outcomes.count("win")
        draws = outcomes.count("draw")
        losses = outcomes.count("loss")

        half = self._num_episodes // 2
        first_half_wins = outcomes[:half].count("win")
        second_half_wins = outcomes[half:].count("win")

        return EvaluationResult(
            opponent_name=self._opponent_name,
            win_rate=wins / self._num_episodes,
            draw_rate=draws / self._num_episodes,
            loss_rate=losses / self._num_episodes,
            avg_score_diff=float(np.mean(score_diffs)),
            avg_episode_length=float(np.mean(episode_lengths)),
            total_games=self._num_episodes,
            score_std=float(np.std(score_diffs)),
            win_rate_first_half=first_half_wins / half if half > 0 else 0.0,
            win_rate_second_half=second_half_wins / (self._num_episodes - half) if (self._num_episodes - half) > 0 else 0.0,
        )
