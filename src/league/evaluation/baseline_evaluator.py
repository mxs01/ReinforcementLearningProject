"""
@fileoverview: Baseline evaluator using HockeyEnv_BasicOpponent with built-in opponents.
@module: league.evaluation.baseline_evaluator
@description: Evaluates agents against fixed baselines (Weak, Strong BasicOpponent)
              using HockeyEnv_BasicOpponent which has a built-in opponent.
              Only the trained agent's action is predicted - the opponent action
              is handled internally by the environment.
"""

import numpy as np
from hockey.hockey_env import HockeyEnv_BasicOpponent

from agents.base import AbstractAgent
from league.evaluation.base import EvaluationResult


class BaselineEvaluator:
    """Evaluator that uses HockeyEnv_BasicOpponent with built-in BasicOpponent.

    The environment only requires an action from the trained agent (player 1).
    The opponent's action is automatically computed by the built-in BasicOpponent.
    """

    def __init__(
        self,
        weak_opponent: bool = True,
        opponent_name: str = "weak",
        num_episodes: int = 50,
        deterministic: bool = True,
    ) -> None:
        """Initialize baseline evaluator with built-in opponent.

        Args:
            weak_opponent: If True, use weak BasicOpponent; if False, use strong
            opponent_name: Name for logging (e.g., "weak", "strong")
            num_episodes: Number of evaluation episodes
            deterministic: Whether to use deterministic actions
        """
        # Direkte Verwendung von HockeyEnv_BasicOpponent
        # Nur die Aktion des trainierten Agents wird vorhergesagt,
        # die Gegner-Aktion wird vom Environment intern berechnet
        self._env = HockeyEnv_BasicOpponent(weak_opponent=weak_opponent)
        self._opponent_name = opponent_name
        self._num_episodes = num_episodes
        self._deterministic = deterministic

    def _determine_outcome(self, info: dict) -> str:
        """Determine outcome based on winner in info."""
        winner = info.get("winner", 0)
        if winner == 1:
            return "win"
        elif winner == -1:
            return "loss"
        return "draw"

    def _run_single_episode(self, agent: AbstractAgent) -> tuple[str, float, int]:
        """Run a single evaluation episode.

        Args:
            agent: The agent to evaluate (plays as Player 1)

        Returns:
            tuple: (outcome, total_reward, episode_length)
        """
        state, _ = self._env.reset()
        done = False
        total_reward = 0.0
        steps = 0
        info = {}

        agent._set_model_to_eval()

        while not done:
            # Agent wählt nur EINE Aktion (4D: x, y, angle, shoot)
            # HockeyEnv_BasicOpponent berechnet die Gegner-Aktion automatisch
            if self._deterministic:
                action = agent.select_action(state, deterministic=True)
            else:
                action = agent.select_action(state)

            # Die step()-Methode von HockeyEnv_BasicOpponent fügt automatisch
            # die Gegner-Aktion hinzu: action2 = np.hstack([action, a2])
            next_state, reward, terminated, truncated, info = self._env.step(action)

            done = terminated or truncated
            total_reward += reward
            state = next_state
            steps += 1

        outcome = self._determine_outcome(info)
        return outcome, total_reward, steps

    def evaluate(self, agent: AbstractAgent) -> EvaluationResult:
        """Evaluate agent against the baseline opponent.

        Args:
            agent: The agent to evaluate

        Returns:
            EvaluationResult with comprehensive metrics
        """
        outcomes = []
        rewards = []
        episode_lengths = []

        for _ in range(self._num_episodes):
            outcome, reward, steps = self._run_single_episode(agent)
            outcomes.append(outcome)
            rewards.append(reward)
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
            # reward ist bereits score_diff
            avg_score_diff=float(np.mean(rewards)),
            avg_episode_length=float(np.mean(episode_lengths)),
            total_games=self._num_episodes,
            score_std=float(np.std(rewards)),
            win_rate_first_half=first_half_wins / half if half > 0 else 0.0,
            win_rate_second_half=second_half_wins / (self._num_episodes - half) if (self._num_episodes - half) > 0 else 0.0,
        )

    def close(self) -> None:
        """Clean up environment."""
        if self._env is not None:
            self._env.close()
