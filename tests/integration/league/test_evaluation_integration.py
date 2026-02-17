"""
Integration tests for LeagueEvaluator: tests evaluation against multiple baselines.
"""

from typing import Callable
from unittest.mock import MagicMock

import numpy as np
import pytest
from pytest_mock import MockerFixture

from league.evaluation.base import Evaluator, EvaluationResult
from league.evaluation.league_evaluator import LeagueEvaluator


@pytest.fixture
def mock_agent(mocker: MockerFixture) -> Callable[[], MagicMock]:
    """Create a mock agent that supports deterministic argument."""

    def _create() -> MagicMock:
        agent = mocker.MagicMock()
        agent.select_action.return_value = np.zeros(4)
        agent._set_model_to_eval.return_value = None
        return agent

    return _create


class TestEvaluatorIntegration:
    """Integration tests for single Evaluator."""

    def test_evaluator_runs_multiple_episodes(self, mocker: MockerFixture, mock_agent: Callable[[], MagicMock]) -> None:
        """Evaluator should run the specified number of episodes."""
        agent = mock_agent()
        opponent = mock_agent()

        # Mock env that runs a quick episode
        mock_env = mocker.MagicMock()
        mock_env.reset.return_value = (np.zeros((18,)), {})
        mock_env.obs_agent_two.return_value = np.zeros((18,))
        mock_env.get_reward_agent_two.return_value = -1.0
        mock_env.get_info_agent_two.return_value = None

        # Each episode is 2 steps
        step_count = [0]

        def step_side_effect(action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
            step_count[0] += 1
            if step_count[0] % 2 == 0:
                return (np.zeros((18,)), 1.0, True, False, {})
            return (np.zeros((18,)), 1.0, False, False, {})

        mock_env.step.side_effect = step_side_effect

        evaluator = Evaluator(
            env=mock_env,
            opponent=opponent,
            opponent_name="test_opponent",
            num_episodes=5,
        )

        result = evaluator.evaluate(agent)

        assert isinstance(result, EvaluationResult)
        assert result.total_games == 5
        assert result.opponent_name == "test_opponent"

    def test_evaluator_calculates_win_rate(self, mocker: MockerFixture, mock_agent: Callable[[], MagicMock]) -> None:
        """Evaluator should correctly calculate win rates."""
        agent = mock_agent()
        opponent = mock_agent()

        mock_env = mocker.MagicMock()
        mock_env.reset.return_value = (np.zeros((18,)), {})
        mock_env.obs_agent_two.return_value = np.zeros((18,))
        mock_env.get_reward_agent_two.return_value = -5.0  # Agent wins
        mock_env.get_info_agent_two.return_value = None
        mock_env.step.return_value = (np.zeros((18,)), 10.0, True, False, {})

        evaluator = Evaluator(
            env=mock_env,
            opponent=opponent,
            opponent_name="weak",
            num_episodes=10,
        )

        result = evaluator.evaluate(agent)

        # All wins (agent score 10.0 > opponent score -5.0)
        assert result.win_rate == 1.0
        assert result.loss_rate == 0.0

    def test_evaluation_result_to_dict(self) -> None:
        """EvaluationResult should convert to dictionary properly."""
        result = EvaluationResult(
            opponent_name="strong",
            win_rate=0.6,
            draw_rate=0.1,
            loss_rate=0.3,
            avg_score_diff=2.5,
            avg_episode_length=150.0,
            total_games=50,
            score_std=1.2,
            win_rate_first_half=0.55,
            win_rate_second_half=0.65,
        )

        d = result.to_dict(prefix="eval")

        assert d["eval/strong/win_rate"] == 0.6
        assert d["eval/strong/draw_rate"] == 0.1
        assert d["eval/strong/loss_rate"] == 0.3
        assert d["eval/strong/avg_score_diff"] == 2.5
        assert "eval/strong/consistency" in d


class TestLeagueEvaluatorIntegration:
    """Integration tests for LeagueEvaluator with multiple baselines."""

    def test_league_evaluator_evaluates_all_baselines(self, mocker: MockerFixture, mock_agent: Callable[[], MagicMock]) -> None:
        """LeagueEvaluator should evaluate against all configured baselines."""
        agent = mock_agent()

        mock_env = mocker.MagicMock()
        mock_env.reset.return_value = (np.zeros((18,)), {})
        mock_env.obs_agent_two.return_value = np.zeros((18,))
        mock_env.get_reward_agent_two.return_value = 0.0
        mock_env.get_info_agent_two.return_value = None
        mock_env.step.return_value = (np.zeros((18,)), 1.0, True, False, {})

        # Mock gym.make to return our mock_env
        mocker.patch("gymnasium.make", return_value=mock_env)

        evaluator = LeagueEvaluator(
            num_episodes_per_opponent=3,
            include_exploiter=False,
        )

        metrics = evaluator.evaluate_all(agent, step=100)

        assert "eval/step" in metrics
        assert metrics["eval/step"] == 100
        assert "eval/weak/win_rate" in metrics
        assert "eval/strong/win_rate" in metrics
        assert "eval/geometric_mean_win_rate" in metrics
        assert "eval/min_win_rate" in metrics

        evaluator.close()

    def test_league_evaluator_with_exploiter(self, mocker: MockerFixture, mock_agent: Callable[[], MagicMock]) -> None:
        """LeagueEvaluator should include exploiter when provided."""
        agent = mock_agent()
        exploiter = mock_agent()

        mock_env = mocker.MagicMock()
        mock_env.reset.return_value = (np.zeros((18,)), {})
        mock_env.obs_agent_two.return_value = np.zeros((18,))
        mock_env.get_reward_agent_two.return_value = 0.0
        mock_env.get_info_agent_two.return_value = None
        mock_env.step.return_value = (np.zeros((18,)), 1.0, True, False, {"winner": 1})

        # Mock gym.make to return our mock_env
        mocker.patch("gymnasium.make", return_value=mock_env)

        evaluator = LeagueEvaluator(
            num_episodes_per_opponent=2,
            include_exploiter=True,
            exploiter=exploiter,
        )

        metrics = evaluator.evaluate_all(agent)

        # Should have exploiter metrics
        assert "eval/exploiter/win_rate" in metrics

        evaluator.close()

    def test_league_evaluator_update_exploiter(self, mocker: MockerFixture, mock_agent: Callable[[], MagicMock]) -> None:
        """LeagueEvaluator should allow updating the exploiter reference."""
        agent = mock_agent()
        exploiter1 = mock_agent()
        exploiter2 = mock_agent()

        mock_env = mocker.MagicMock()
        mock_env.reset.return_value = (np.zeros((18,)), {})
        mock_env.obs_agent_two.return_value = np.zeros((18,))
        mock_env.get_reward_agent_two.return_value = 0.0
        mock_env.get_info_agent_two.return_value = None
        mock_env.step.return_value = (np.zeros((18,)), 1.0, True, False, {"winner": 1})

        # Mock gym.make to return our mock_env
        mocker.patch("gymnasium.make", return_value=mock_env)

        evaluator = LeagueEvaluator(
            num_episodes_per_opponent=1,
            include_exploiter=True,
            exploiter=exploiter1,
        )

        # Update exploiter
        evaluator.update_exploiter(exploiter2)

        # Verify exploiter was updated
        assert evaluator._exploiter is exploiter2

        # Should still work after update
        metrics = evaluator.evaluate_all(agent)
        assert "eval/exploiter/win_rate" in metrics

        evaluator.close()

    def test_geometric_mean_penalizes_weaknesses(self) -> None:
        """Geometric mean should penalize uneven performance."""
        # This is a mathematical property test
        # If one baseline has 0% win rate, geometric mean should be very low

        # Create evaluators with mocked results
        eval1 = EvaluationResult(
            opponent_name="weak",
            win_rate=0.9,
            draw_rate=0.05,
            loss_rate=0.05,
            avg_score_diff=5.0,
            avg_episode_length=100.0,
            total_games=20,
            score_std=1.0,
            win_rate_first_half=0.9,
            win_rate_second_half=0.9,
        )

        eval2 = EvaluationResult(
            opponent_name="strong",
            win_rate=0.1,  # Very low
            draw_rate=0.1,
            loss_rate=0.8,
            avg_score_diff=-3.0,
            avg_episode_length=120.0,
            total_games=20,
            score_std=2.0,
            win_rate_first_half=0.1,
            win_rate_second_half=0.1,
        )

        # Calculate geometric mean manually
        win_rates = [max(0.01, eval1.win_rate), max(0.01, eval2.win_rate)]
        geo_mean = np.exp(np.mean(np.log(win_rates)))

        # Geometric mean is much lower than arithmetic mean
        arith_mean = np.mean([eval1.win_rate, eval2.win_rate])
        assert geo_mean < arith_mean


class TestEvaluatorEdgeCases:
    """Edge case tests for evaluation."""

    def test_evaluator_handles_all_draws(self, mocker: MockerFixture, mock_agent: Callable[[], MagicMock]) -> None:
        """Evaluator should handle episodes that all end in draws."""
        agent = mock_agent()
        opponent = mock_agent()

        mock_env = mocker.MagicMock()
        mock_env.reset.return_value = (np.zeros((18,)), {})
        mock_env.obs_agent_two.return_value = np.zeros((18,))
        mock_env.get_reward_agent_two.return_value = 5.0  # Same as agent
        mock_env.get_info_agent_two.return_value = None
        mock_env.step.return_value = (np.zeros((18,)), 5.0, True, False, {})

        evaluator = Evaluator(
            env=mock_env,
            opponent=opponent,
            opponent_name="equal",
            num_episodes=10,
        )

        result = evaluator.evaluate(agent)

        assert result.draw_rate == 1.0
        assert result.win_rate == 0.0
        assert result.loss_rate == 0.0

    def test_evaluator_handles_all_losses(self, mocker: MockerFixture, mock_agent: Callable[[], MagicMock]) -> None:
        """Evaluator should handle episodes that all end in losses."""
        agent = mock_agent()
        opponent = mock_agent()

        mock_env = mocker.MagicMock()
        mock_env.reset.return_value = (np.zeros((18,)), {})
        mock_env.obs_agent_two.return_value = np.zeros((18,))
        mock_env.get_reward_agent_two.return_value = 10.0  # Opponent wins
        mock_env.get_info_agent_two.return_value = None
        mock_env.step.return_value = (np.zeros((18,)), -5.0, True, False, {})

        evaluator = Evaluator(
            env=mock_env,
            opponent=opponent,
            opponent_name="stronger",
            num_episodes=10,
        )

        result = evaluator.evaluate(agent)

        assert result.loss_rate == 1.0
        assert result.win_rate == 0.0
        assert result.draw_rate == 0.0
