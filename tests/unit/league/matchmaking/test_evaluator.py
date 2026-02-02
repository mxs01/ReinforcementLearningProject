import pytest
from league.matchmaking.matchmaker import ClassicMatchmaker
from league.matchmaking.payoff_matrix import PayOffMatrix
from league.matchmaking.elo_scorer import EloScorer
from league.orchestrator.role_wrapper import AgentRole
from league.evaluation import LeagueEvaluator


from hockey.hockey_env import HockeyEnv_BasicOpponent


@pytest.fixture(scope="function")
def matchmaker() -> ClassicMatchmaker:
    opponent_pool_size = 5
    payoff_matrix = PayOffMatrix(opponent_pool_size=opponent_pool_size)
    elo_scorer = EloScorer()

    main_agent_id = 1
    matchmkr = ClassicMatchmaker(
        main_agent_id=main_agent_id, scorer=elo_scorer, payoff_matrix=payoff_matrix, epsilon_pfsp=0.8)
    matchmkr.get_payoff_matrix().assign_agent_id(2)
    matchmkr.get_payoff_matrix().assign_agent_id(3)
    matchmkr.get_elo_scorer().add_agent(2)
    matchmkr.get_elo_scorer().add_agent(3)
    return matchmkr


def test_evaluate_returns_result(matchmaker: ClassicMatchmaker) -> None:
    opponent_id = 2
    initial_payoff = matchmaker.payoff_matrix.get_win_ratio(
        matchmaker.main_agent_id, opponent_id)
    initial_elo_main = matchmaker.scorer.get_elo_score(
        matchmaker.main_agent_id)
    initial_elo_opponent = matchmaker.scorer.get_elo_score(opponent_id)

    matrix_result = 1.0  # Main agent wins
    elo_result = 1.0     # Main agent wins

    matchmaker.update_matchmaking(
        opponent_id=opponent_id,
        matrix_result=matrix_result,
        elo_result=elo_result
    )

    updated_payoff = matchmaker.payoff_matrix.get_win_ratio(
        matchmaker.main_agent_id, opponent_id)
    updated_elo_main = matchmaker.scorer.get_elo_score(
        matchmaker.main_agent_id)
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
    payoff_matrix.update_payoff(
        main_agent_id=agent_a, opponent_id=agent_b, result=1)  # A wins
    payoff_matrix.update_payoff(
        main_agent_id=agent_a, opponent_id=agent_b, result=0)  # Draw
    payoff_matrix.update_payoff(
        main_agent_id=agent_a, opponent_id=agent_b, result=-1)  # B wins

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
        payoff_matrix.update_payoff(
            main_agent_id=agent_a, opponent_id=agent_b, result=1)  # A wins
    for _ in range(3):
        payoff_matrix.update_payoff(
            main_agent_id=agent_a, opponent_id=agent_b, result=0)  # Draw
    for _ in range(2):
        payoff_matrix.update_payoff(
            main_agent_id=agent_a, opponent_id=agent_b, result=-1)  # B wins

    wins = payoff_matrix.counts[payoff_matrix.agent_id_to_matrix_idx[agent_a],
                                payoff_matrix.agent_id_to_matrix_idx[agent_b], 0]
    draws = payoff_matrix.counts[payoff_matrix.agent_id_to_matrix_idx[agent_a],
                                 payoff_matrix.agent_id_to_matrix_idx[agent_b], 1]
    losses = payoff_matrix.counts[payoff_matrix.agent_id_to_matrix_idx[agent_a],
                                  payoff_matrix.agent_id_to_matrix_idx[agent_b], 2]

    total_games = wins + draws + losses
    win_ratio = (wins + 0.5 * draws) / total_games if total_games > 0 else 0.0

    # Consistency metric: higher when results are more skewed
    if win_ratio in [0.0, 1.0]:
        consistency = 1.0
    else:
        consistency = 4 * win_ratio * (1 - win_ratio)

    assert consistency < 1.0


# def test_league_evaluator_all_baselines() -> None:
#     evaluator = LeagueEvaluator(env=None,
#                                 weak_opponent=HockeyEnv_BasicOpponent(
#                                     weak_opponent=True),
#                                 strong_opponent=HockeyEnv_BasicOpponent(
#                                     weak_opponent=False),
#                                 main_exploiter=None
#                                 )
#     baselines = evaluator.get_all_baseline_ids()
#     assert isinstance(baselines, list)
#     assert all(isinstance(baseline_id, int) for baseline_id in baselines)
	