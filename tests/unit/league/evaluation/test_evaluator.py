import pytest
from league.matchmaking.matchmaker import ClassicMatchmaker
from league.matchmaking.payoff_matrix import PayOffMatrix


def test_evaluate_returns_result(matchmaker: ClassicMatchmaker) -> None:
    opponent_id = 2
    initial_payoff = matchmaker.payoff_matrix.get_win_ratio(matchmaker.main_agent_id, opponent_id)
    initial_elo_main = matchmaker.scorer.get_elo_score(matchmaker.main_agent_id)
    initial_elo_opponent = matchmaker.scorer.get_elo_score(opponent_id)

    matrix_result = 1.0  # Main agent wins
    elo_result = 1.0  # Main agent wins

    matchmaker.update_matchmaking(agent_id=matchmaker.main_agent_id, opponent_id=opponent_id, matrix_result=matrix_result, elo_result=elo_result)

    updated_payoff = matchmaker.payoff_matrix.get_win_ratio(matchmaker.main_agent_id, opponent_id)
    updated_elo_main = matchmaker.scorer.get_elo_score(matchmaker.main_agent_id)
    updated_elo_opponent = matchmaker.scorer.get_elo_score(opponent_id)

    assert updated_payoff != initial_payoff
    assert updated_elo_main > initial_elo_main
    assert updated_elo_opponent < initial_elo_opponent


def test_win_rate_calculation() -> None:
    payoff_matrix = PayOffMatrix(opponent_pool_size=3)
    agent_a = 1
    agent_b = 2

    payoff_matrix.assign_agent_id(agent_a)
    payoff_matrix.assign_agent_id(agent_b)

    # Simulate some matches
    payoff_matrix.update_payoff(main_agent_id=agent_a, opponent_id=agent_b, result=1)  # A wins
    payoff_matrix.update_payoff(main_agent_id=agent_a, opponent_id=agent_b, result=0)  # Draw
    payoff_matrix.update_payoff(main_agent_id=agent_a, opponent_id=agent_b, result=-1)  # B wins

    win_ratio = payoff_matrix.get_win_ratio(agent_a, agent_b)
    assert win_ratio == pytest.approx(0.5)


def test_consistency_metric() -> None:
    payoff_matrix = PayOffMatrix(opponent_pool_size=3)
    agent_a = 1
    agent_b = 2

    payoff_matrix.assign_agent_id(agent_a)
    payoff_matrix.assign_agent_id(agent_b)

    # Simulate some matches
    for _ in range(5):
        payoff_matrix.update_payoff(main_agent_id=agent_a, opponent_id=agent_b, result=1)  # A wins
    for _ in range(3):
        payoff_matrix.update_payoff(main_agent_id=agent_a, opponent_id=agent_b, result=0)  # Draw
    for _ in range(2):
        payoff_matrix.update_payoff(main_agent_id=agent_a, opponent_id=agent_b, result=-1)  # B wins

    wins = payoff_matrix.counts[payoff_matrix.agent_id_to_matrix_idx[agent_a], payoff_matrix.agent_id_to_matrix_idx[agent_b], 0]
    draws = payoff_matrix.counts[payoff_matrix.agent_id_to_matrix_idx[agent_a], payoff_matrix.agent_id_to_matrix_idx[agent_b], 1]
    losses = payoff_matrix.counts[payoff_matrix.agent_id_to_matrix_idx[agent_a], payoff_matrix.agent_id_to_matrix_idx[agent_b], 2]

    total_games = wins + draws + losses
    win_ratio = (wins + 0.5 * draws) / total_games if total_games > 0 else 0.0

    # Consistency metric: higher when results are more skewed
    if win_ratio in [0.0, 1.0]:
        consistency = 1.0
    else:
        consistency = 4 * win_ratio * (1 - win_ratio)

    assert consistency < 1.0


class TestLeagueEvaluatorExploiterEnv:
    """Tests for LeagueEvaluator's exploiter environment handling."""

    def test_hockey_env_direct_instantiation_has_obs_agent_two(self) -> None:
        """Test that directly instantiated HockeyEnv has obs_agent_two() method.

        Direct instantiation is preferred over gym.make() when custom methods
        like obs_agent_two() are needed, as gym.make() wraps the env in
        OrderEnforcing which hides these methods.
        """
        from hockey.hockey_env import HockeyEnv

        # Direct instantiation - the clean way
        env = HockeyEnv()

        # Reset to initialize the environment state
        env.reset()

        # obs_agent_two() should be directly accessible
        assert hasattr(env, "obs_agent_two")

        # Verify the method returns valid observation
        obs_two = env.obs_agent_two()
        assert obs_two is not None
        assert hasattr(obs_two, "__len__")  # Should be array-like

        env.close()

    def test_league_evaluator_exploiter_evaluation_runs(self) -> None:
        """Test that LeagueEvaluator can evaluate against an exploiter without AttributeError."""
        from unittest.mock import MagicMock
        from league.evaluation.league_evaluator import LeagueEvaluator

        # Create mock agents
        mock_agent = MagicMock()
        mock_agent.select_action.return_value = [0.0, 0.0, 0.0, 0.0]
        mock_agent._set_model_to_eval = MagicMock()

        mock_exploiter = MagicMock()
        mock_exploiter.select_action.return_value = [0.0, 0.0, 0.0, 0.0]
        mock_exploiter._set_model_to_eval = MagicMock()

        # Create evaluator with exploiter
        evaluator = LeagueEvaluator(
            num_episodes_per_opponent=1,  # Just 1 episode for speed
            include_exploiter=True,
            exploiter=mock_exploiter,
        )

        try:
            # This should not raise AttributeError anymore
            result = evaluator._evaluate_against_exploiter(mock_agent)
            assert result is not None
            assert result.opponent_name == "exploiter"
            assert result.total_games == 1
        finally:
            evaluator.close()
