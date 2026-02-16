import pytest
from pytest_mock import MockerFixture
from league.matchmaking.matchmaker import ClassicMatchmaker
from league.matchmaking.payoff_matrix import PayOffMatrix
from league.matchmaking.elo_scorer import EloScorer
from league.orchestrator.role_wrapper import AgentRole


def test_sample_opponent_exploiter_role(matchmaker: ClassicMatchmaker) -> None:
    role = AgentRole.MAIN_EXPLOITER
    agent_id, opponent_id = matchmaker.sample_opponent(role=role)
    assert agent_id == matchmaker.main_agent_id
    assert opponent_id == matchmaker.main_agent_id


def test_sample_opponent_uses_elo(matchmaker: ClassicMatchmaker, mocker: MockerFixture) -> None:
    mocker.patch("random.random", return_value=0.9)
    mock_get_most_similar_elo_id = mocker.patch.object(matchmaker.scorer, "get_most_similar_elo_id", return_value=(2, 3))

    agent_id, opponent_id = matchmaker.sample_opponent()

    mock_get_most_similar_elo_id.assert_called_once_with(matchmaker.main_agent_id)
    assert agent_id == 2
    assert opponent_id == 3


def test_sample_opponent_uses_pfsp(matchmaker: ClassicMatchmaker, mocker: MockerFixture) -> None:
    mocker.patch("random.random", return_value=0.5)
    mock_sample_match = mocker.patch.object(matchmaker.payoff_matrix, "sample_match", return_value=(4, 5))

    agent_id, opponent_id = matchmaker.sample_opponent()

    mock_sample_match.assert_called_once()
    assert agent_id == 4
    assert opponent_id == 5


def test_sample_opponent_fallbacks_to_pfsp_on_elo_error(matchmaker: ClassicMatchmaker, mocker: MockerFixture) -> None:
    mocker.patch("random.random", return_value=0.9)
    mocker.patch.object(matchmaker.scorer, "get_most_similar_elo_id", side_effect=RuntimeError("boom"))
    mock_sample_match = mocker.patch.object(matchmaker.payoff_matrix, "sample_match", return_value=(4, 5))

    agent_id, opponent_id = matchmaker.sample_opponent()

    mock_sample_match.assert_called_once()
    assert agent_id == 4
    assert opponent_id == 5


def test_update_matchmaking(matchmaker: ClassicMatchmaker) -> None:
    opponent_id = 2
    matrix_result = 1.0
    elo_result = 1.0

    initial_payoff = matchmaker.payoff_matrix.get_win_ratio(matchmaker.main_agent_id, opponent_id)
    initial_elo_main = matchmaker.scorer.get_elo_score(matchmaker.main_agent_id)
    initial_elo_opponent = matchmaker.scorer.get_elo_score(opponent_id)

    matchmaker.update_matchmaking(matchmaker.main_agent_id, opponent_id, matrix_result, elo_result)

    updated_payoff = matchmaker.payoff_matrix.get_win_ratio(matchmaker.main_agent_id, opponent_id)
    updated_elo_main = matchmaker.scorer.get_elo_score(matchmaker.main_agent_id)
    updated_elo_opponent = matchmaker.scorer.get_elo_score(opponent_id)

    assert updated_payoff != initial_payoff
    assert updated_elo_main != initial_elo_main
    assert updated_elo_opponent != initial_elo_opponent


def test_update_matchmaking_draw() -> None:
    payoff_matrix = PayOffMatrix(opponent_pool_size=5)
    elo_scorer = EloScorer(initial_elo=1000.0)
    matchmaker = ClassicMatchmaker(main_agent_id=1, scorer=elo_scorer, payoff_matrix=payoff_matrix, epsilon_pfsp=0.8)
    payoff_matrix.assign_agent_id(1)
    payoff_matrix.assign_agent_id(2)
    elo_scorer.add_agent(1)
    elo_scorer.add_agent(2)

    initial_elo_main = elo_scorer.get_elo_score(1)
    initial_elo_opp = elo_scorer.get_elo_score(2)

    # Draw result
    matchmaker.update_matchmaking(agent_id=1, opponent_id=2, matrix_result=0.0, elo_result=0.5)

    # ELO should stay approximately the same for equal-rated players
    assert elo_scorer.get_elo_score(1) == pytest.approx(initial_elo_main, abs=1.0)
    assert elo_scorer.get_elo_score(2) == pytest.approx(initial_elo_opp, abs=1.0)


def test_get_payoff_matrix_returns_instance(matchmaker: ClassicMatchmaker) -> None:
    pm = matchmaker.get_payoff_matrix()
    assert pm is matchmaker.payoff_matrix
    assert isinstance(pm, PayOffMatrix)


def test_get_elo_scorer_returns_instance(matchmaker: ClassicMatchmaker) -> None:
    scorer = matchmaker.get_elo_scorer()
    assert scorer is matchmaker.scorer
    assert isinstance(scorer, EloScorer)


def test_set_main_agent_id(matchmaker: ClassicMatchmaker) -> None:
    original_id = matchmaker.get_main_agent_id()
    # Use an agent ID that is already registered in the payoff matrix (agent 2 is registered in the fixture)
    matchmaker.set_main_agent_id(2)
    assert matchmaker.get_main_agent_id() == 2
    # Restore for other tests
    matchmaker.set_main_agent_id(original_id)
