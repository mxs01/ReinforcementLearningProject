"""Tests for the evaluation subsystem: EvaluationResult, Evaluator, BaselineEvaluator, LeagueEvaluator.

Tests are fully mocked (no real Hockey environment) so they run fast and deterministically.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from league.evaluation.base import EvaluationResult, Evaluator
from league.evaluation.baseline_evaluator import BaselineEvaluator
from league.evaluation.league_evaluator import LeagueEvaluator


# ============================================================================
# EvaluationResult tests
# ============================================================================


class TestEvaluationResult:
    """Tests for the EvaluationResult dataclass."""

    def _make_result(self, **overrides: object) -> EvaluationResult:
        defaults = dict(
            opponent_name="weak",
            win_rate=0.6,
            draw_rate=0.2,
            loss_rate=0.2,
            avg_score_diff=1.5,
            avg_episode_length=50.0,
            total_games=10,
            score_std=0.8,
            win_rate_first_half=0.6,
            win_rate_second_half=0.6,
        )
        defaults.update(overrides)
        return EvaluationResult(**defaults)

    def test_to_dict_no_prefix(self) -> None:
        result = self._make_result()
        d = result.to_dict()
        assert d["weak/win_rate"] == 0.6
        assert d["weak/draw_rate"] == 0.2
        assert d["weak/loss_rate"] == 0.2
        assert d["weak/avg_score_diff"] == 1.5
        assert d["weak/avg_episode_length"] == 50.0
        assert "weak/score_std" in d
        assert "weak/consistency" in d

    def test_to_dict_with_prefix(self) -> None:
        result = self._make_result(opponent_name="strong")
        d = result.to_dict(prefix="eval")
        assert "eval/strong/win_rate" in d
        assert d["eval/strong/win_rate"] == 0.6

    def test_consistency_metric_perfect_consistency(self) -> None:
        """When first_half == second_half, consistency = 1.0."""
        result = self._make_result(win_rate_first_half=0.5, win_rate_second_half=0.5)
        d = result.to_dict()
        assert d["weak/consistency"] == pytest.approx(1.0)

    def test_consistency_metric_worst_case(self) -> None:
        """When first_half=1.0 and second_half=0.0, consistency = 0.0."""
        result = self._make_result(win_rate_first_half=1.0, win_rate_second_half=0.0)
        d = result.to_dict()
        assert d["weak/consistency"] == pytest.approx(0.0)

    def test_frozen_dataclass(self) -> None:
        result = self._make_result()
        with pytest.raises(AttributeError):
            result.win_rate = 0.9  # type: ignore[misc]


# ============================================================================
# Evaluator (base) tests
# ============================================================================


class TestEvaluator:
    """Tests for Evaluator._determine_outcome and evaluate()."""

    def _make_mock_env(self, episode_results: list[tuple]) -> MagicMock:
        """Create a mock env that yields the given (reward, terminated, truncated, info) sequences."""
        env = MagicMock()
        env.reset.return_value = (np.zeros(18), {})
        env.obs_agent_two.return_value = np.zeros(18)
        env.get_reward_agent_two.return_value = 0.0
        env.get_info_agent_two.return_value = {}

        step_returns = []
        for reward, terminated, truncated, info in episode_results:
            step_returns.append((np.zeros(18), reward, terminated, truncated, info))
        env.step.side_effect = step_returns
        return env

    def _make_mock_agent(self) -> MagicMock:
        agent = MagicMock()
        agent.select_action.return_value = np.zeros(4)
        agent._set_model_to_eval.return_value = None
        return agent

    def test_determine_outcome_win(self) -> None:
        env = MagicMock()
        evaluator = Evaluator(env=env, opponent=MagicMock(), opponent_name="test", num_episodes=1)
        assert evaluator._determine_outcome(10.0, 5.0) == "win"

    def test_determine_outcome_loss(self) -> None:
        env = MagicMock()
        evaluator = Evaluator(env=env, opponent=MagicMock(), opponent_name="test", num_episodes=1)
        assert evaluator._determine_outcome(2.0, 5.0) == "loss"

    def test_determine_outcome_draw(self) -> None:
        env = MagicMock()
        evaluator = Evaluator(env=env, opponent=MagicMock(), opponent_name="test", num_episodes=1)
        assert evaluator._determine_outcome(5.0, 5.0) == "draw"

    def test_evaluate_returns_correct_metrics(self) -> None:
        """evaluate() with 2 episodes: 1 win, 1 loss."""
        agent = self._make_mock_agent()
        opponent = self._make_mock_agent()

        # Episode 1: agent score > opponent score → win, 1 step
        # Episode 2: agent score < opponent score → loss, 1 step
        env = MagicMock()
        env.reset.return_value = (np.zeros(18), {})
        env.obs_agent_two.return_value = np.zeros(18)

        episode_count = [0]

        def step_side_effect(action: np.ndarray) -> tuple:
            episode_count[0] += 1
            if episode_count[0] == 1:
                return (np.zeros(18), 5.0, True, False, {})
            else:
                return (np.zeros(18), -3.0, True, False, {})

        env.step.side_effect = step_side_effect

        # Opponent score: first ep=0, second ep=0
        env.get_reward_agent_two.return_value = 0.0
        env.get_info_agent_two.return_value = {}

        evaluator = Evaluator(env=env, opponent=opponent, opponent_name="test", num_episodes=2)
        result = evaluator.evaluate(agent)

        assert result.total_games == 2
        assert result.win_rate == pytest.approx(0.5)
        assert result.opponent_name == "test"
        assert result.avg_episode_length == pytest.approx(1.0)

    def test_run_single_episode_sets_eval_mode(self) -> None:
        """Both agent and opponent are set to eval mode during episode."""
        agent = self._make_mock_agent()
        opponent = self._make_mock_agent()

        env = MagicMock()
        env.reset.return_value = (np.zeros(18), {})
        env.obs_agent_two.return_value = np.zeros(18)
        env.step.return_value = (np.zeros(18), 1.0, True, False, {})
        env.get_reward_agent_two.return_value = 0.0
        env.get_info_agent_two.return_value = {}

        evaluator = Evaluator(env=env, opponent=opponent, opponent_name="test", num_episodes=1)
        evaluator._run_single_episode(agent)

        agent._set_model_to_eval.assert_called_once()
        opponent._set_model_to_eval.assert_called_once()


# ============================================================================
# BaselineEvaluator tests
# ============================================================================


class TestBaselineEvaluator:
    """Tests for BaselineEvaluator (uses HockeyEnv_BasicOpponent)."""

    def test_determine_outcome_win(self) -> None:
        """winner=1 maps to 'win'."""
        with patch("league.evaluation.baseline_evaluator.HockeyEnv_BasicOpponent"):
            evaluator = BaselineEvaluator(weak_opponent=True, opponent_name="weak")
        assert evaluator._determine_outcome({"winner": 1}) == "win"

    def test_determine_outcome_loss(self) -> None:
        """winner=-1 maps to 'loss'."""
        with patch("league.evaluation.baseline_evaluator.HockeyEnv_BasicOpponent"):
            evaluator = BaselineEvaluator(weak_opponent=True, opponent_name="weak")
        assert evaluator._determine_outcome({"winner": -1}) == "loss"

    def test_determine_outcome_draw(self) -> None:
        """winner=0 maps to 'draw'."""
        with patch("league.evaluation.baseline_evaluator.HockeyEnv_BasicOpponent"):
            evaluator = BaselineEvaluator(weak_opponent=True, opponent_name="weak")
        assert evaluator._determine_outcome({"winner": 0}) == "draw"

    def test_determine_outcome_missing_winner(self) -> None:
        """Missing 'winner' key defaults to 'draw'."""
        with patch("league.evaluation.baseline_evaluator.HockeyEnv_BasicOpponent"):
            evaluator = BaselineEvaluator(weak_opponent=True, opponent_name="weak")
        assert evaluator._determine_outcome({}) == "draw"

    def test_evaluate_returns_evaluation_result(self) -> None:
        """evaluate() returns a complete EvaluationResult."""
        with patch("league.evaluation.baseline_evaluator.HockeyEnv_BasicOpponent") as MockEnv:
            mock_env = MagicMock()
            MockEnv.return_value = mock_env
            mock_env.reset.return_value = (np.zeros(18), {})
            # 2 episodes, each 1 step: first win, second loss
            mock_env.step.side_effect = [
                (np.zeros(18), 1.0, True, False, {"winner": 1}),
                (np.zeros(18), -1.0, True, False, {"winner": -1}),
            ]

            evaluator = BaselineEvaluator(
                weak_opponent=True,
                opponent_name="weak",
                num_episodes=2,
            )

        agent = MagicMock()
        agent.select_action.return_value = np.zeros(4)
        agent._set_model_to_eval.return_value = None

        result = evaluator.evaluate(agent)

        assert isinstance(result, EvaluationResult)
        assert result.total_games == 2
        assert result.win_rate == pytest.approx(0.5)
        assert result.loss_rate == pytest.approx(0.5)
        assert result.opponent_name == "weak"

    def test_close_calls_env_close(self) -> None:
        with patch("league.evaluation.baseline_evaluator.HockeyEnv_BasicOpponent") as MockEnv:
            mock_env = MagicMock()
            MockEnv.return_value = mock_env
            evaluator = BaselineEvaluator(weak_opponent=True, opponent_name="weak")

        evaluator.close()
        mock_env.close.assert_called_once()

    def test_run_single_episode_sets_agent_eval(self) -> None:
        """Agent is set to eval mode before episode."""
        with patch("league.evaluation.baseline_evaluator.HockeyEnv_BasicOpponent") as MockEnv:
            mock_env = MagicMock()
            MockEnv.return_value = mock_env
            mock_env.reset.return_value = (np.zeros(18), {})
            mock_env.step.return_value = (np.zeros(18), 0.0, True, False, {"winner": 0})
            evaluator = BaselineEvaluator(weak_opponent=True, opponent_name="test", num_episodes=1)

        agent = MagicMock()
        agent.select_action.return_value = np.zeros(4)
        evaluator._run_single_episode(agent)

        agent._set_model_to_eval.assert_called_once()


# ============================================================================
# LeagueEvaluator tests
# ============================================================================


class TestLeagueEvaluator:
    """Tests for LeagueEvaluator composite evaluation."""

    def _make_evaluator_with_mocked_baselines(
        self,
        weak_result: EvaluationResult | None = None,
        strong_result: EvaluationResult | None = None,
        include_exploiter: bool = False,
        exploiter: MagicMock | None = None,
    ) -> LeagueEvaluator:
        """Create a LeagueEvaluator with mocked internal baseline evaluators."""
        with patch("league.evaluation.league_evaluator.BaselineEvaluator") as MockBaseline:
            weak_eval = MagicMock()
            strong_eval = MagicMock()
            MockBaseline.side_effect = [weak_eval, strong_eval]

            evaluator = LeagueEvaluator(
                num_episodes_per_opponent=10,
                include_exploiter=include_exploiter,
                exploiter=exploiter,
            )

        if weak_result is None:
            weak_result = EvaluationResult(
                opponent_name="weak",
                win_rate=0.8,
                draw_rate=0.1,
                loss_rate=0.1,
                avg_score_diff=2.0,
                avg_episode_length=50.0,
                total_games=10,
                score_std=0.5,
                win_rate_first_half=0.8,
                win_rate_second_half=0.8,
            )
        if strong_result is None:
            strong_result = EvaluationResult(
                opponent_name="strong",
                win_rate=0.4,
                draw_rate=0.3,
                loss_rate=0.3,
                avg_score_diff=-0.5,
                avg_episode_length=60.0,
                total_games=10,
                score_std=1.0,
                win_rate_first_half=0.4,
                win_rate_second_half=0.4,
            )

        evaluator._weak_evaluator.evaluate.return_value = weak_result
        evaluator._strong_evaluator.evaluate.return_value = strong_result

        return evaluator

    def test_evaluate_all_returns_metrics_dict(self) -> None:
        evaluator = self._make_evaluator_with_mocked_baselines()
        agent = MagicMock()
        metrics = evaluator.evaluate_all(agent, step=100)

        assert "eval/step" in metrics
        assert metrics["eval/step"] == 100
        assert "eval/weak/win_rate" in metrics
        assert "eval/strong/win_rate" in metrics
        assert "eval/geometric_mean_win_rate" in metrics
        assert "eval/min_win_rate" in metrics

    def test_geometric_mean_penalizes_weakness(self) -> None:
        """Geometric mean is lower than arithmetic mean when win rates differ."""
        evaluator = self._make_evaluator_with_mocked_baselines(
            weak_result=EvaluationResult(
                opponent_name="weak",
                win_rate=0.9,
                draw_rate=0.05,
                loss_rate=0.05,
                avg_score_diff=3.0,
                avg_episode_length=40.0,
                total_games=10,
                score_std=0.3,
                win_rate_first_half=0.9,
                win_rate_second_half=0.9,
            ),
            strong_result=EvaluationResult(
                opponent_name="strong",
                win_rate=0.1,
                draw_rate=0.1,
                loss_rate=0.8,
                avg_score_diff=-2.0,
                avg_episode_length=70.0,
                total_games=10,
                score_std=1.5,
                win_rate_first_half=0.1,
                win_rate_second_half=0.1,
            ),
        )
        agent = MagicMock()
        metrics = evaluator.evaluate_all(agent, step=0)

        arithmetic_mean = (0.9 + 0.1) / 2  # 0.5
        geo_mean = metrics["eval/geometric_mean_win_rate"]
        assert geo_mean < arithmetic_mean

    def test_min_win_rate_reflects_worst_case(self) -> None:
        evaluator = self._make_evaluator_with_mocked_baselines()
        agent = MagicMock()
        metrics = evaluator.evaluate_all(agent, step=0)

        # weak=0.8, strong=0.4 → min = 0.4
        assert metrics["eval/min_win_rate"] == pytest.approx(0.4)

    def test_evaluate_against_exploiter_returns_none_when_no_exploiter(self) -> None:
        evaluator = self._make_evaluator_with_mocked_baselines(include_exploiter=False)
        agent = MagicMock()
        result = evaluator._evaluate_against_exploiter(agent)
        assert result is None

    def test_evaluate_against_exploiter_returns_none_when_include_false(self) -> None:
        """Even with an exploiter set, if include_exploiter=False, returns None."""
        mock_exploiter = MagicMock()
        evaluator = self._make_evaluator_with_mocked_baselines(include_exploiter=False, exploiter=mock_exploiter)
        agent = MagicMock()
        result = evaluator._evaluate_against_exploiter(agent)
        assert result is None

    def test_update_exploiter(self) -> None:
        evaluator = self._make_evaluator_with_mocked_baselines()
        new_exploiter = MagicMock()
        evaluator.update_exploiter(new_exploiter)
        assert evaluator._exploiter is new_exploiter

    def test_close_calls_baseline_close(self) -> None:
        evaluator = self._make_evaluator_with_mocked_baselines()
        evaluator.close()

        evaluator._weak_evaluator.close.assert_called_once()
        evaluator._strong_evaluator.close.assert_called_once()

    def test_close_with_exploiter_env(self) -> None:
        evaluator = self._make_evaluator_with_mocked_baselines()
        mock_env = MagicMock()
        evaluator._exploiter_env = mock_env

        evaluator.close()

        mock_env.close.assert_called_once()

    def test_evaluate_all_includes_exploiter_metrics(self) -> None:
        """When exploiter is included, its metrics appear in the output."""
        mock_exploiter = MagicMock()
        mock_exploiter.select_action.return_value = np.zeros(4)
        mock_exploiter._set_model_to_eval.return_value = None

        evaluator = self._make_evaluator_with_mocked_baselines(include_exploiter=True, exploiter=mock_exploiter)

        # Mock _evaluate_against_exploiter to return a result
        exploiter_result = EvaluationResult(
            opponent_name="exploiter",
            win_rate=0.5,
            draw_rate=0.3,
            loss_rate=0.2,
            avg_score_diff=0.0,
            avg_episode_length=55.0,
            total_games=10,
            score_std=0.7,
            win_rate_first_half=0.5,
            win_rate_second_half=0.5,
        )
        evaluator._evaluate_against_exploiter = MagicMock(return_value=exploiter_result)

        agent = MagicMock()
        metrics = evaluator.evaluate_all(agent, step=50)

        assert "eval/exploiter/win_rate" in metrics
        assert metrics["eval/exploiter/win_rate"] == 0.5
