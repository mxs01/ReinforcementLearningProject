import pytest
from league.orchestrator.role_wrapper import AgentRole, RoleWrapper, MainAgentRole, MainExploiterRole, LeagueExploiterRole
from league.matchmaking.payoff_matrix import PayOffMatrix


@pytest.fixture(scope="function")
def role_wrapper(payoff_matrix: PayOffMatrix) -> RoleWrapper:
    return RoleWrapper(payoff_matrix=payoff_matrix)


@pytest.fixture(scope="function")
def main_agent_role() -> MainAgentRole:
    return MainAgentRole(agent_id=1)


@pytest.fixture(scope="function")
def main_exploiter_role() -> MainExploiterRole:
    return MainExploiterRole(agent_id=1)


@pytest.fixture(scope="function")
def league_exploiter_role() -> LeagueExploiterRole:
    return LeagueExploiterRole(agent_id=1)


@pytest.fixture(scope="function")
def payoff_matrix() -> PayOffMatrix:
    opponent_pool_size = 5
    return PayOffMatrix(opponent_pool_size=opponent_pool_size)


def test_main_agent_role_init(main_agent_role: MainAgentRole) -> None:
    assert main_agent_role.role == AgentRole.MAIN_AGENT
    assert main_agent_role.agent_id == 1


def test_main_exploiter_role_init(main_exploiter_role: MainExploiterRole) -> None:
    assert main_exploiter_role.role == AgentRole.MAIN_EXPLOITER
    assert main_exploiter_role.agent_id == 1


def test_league_exploiter_role_init(league_exploiter_role: LeagueExploiterRole) -> None:
    assert league_exploiter_role.role == AgentRole.LEAGUE_EXPLOITER
    assert league_exploiter_role.agent_id == 1


def test_main_agent_update_stats(main_agent_role: MainAgentRole) -> None:
    main_agent_role.update_stats("win")
    assert main_agent_role.games_played == 1
    assert main_agent_role.wins == 1
    assert main_agent_role.draws == 0
    assert main_agent_role.losses == 0

    for i in range(5):
        main_agent_role.update_stats("win")

    for i in range(3):
        main_agent_role.update_stats("loss")

    for i in range(2):
        main_agent_role.update_stats("draw")

    assert main_agent_role.games_played == 11
    assert main_agent_role.wins == 6
    assert main_agent_role.draws == 2
    assert main_agent_role.losses == 3


def test_main_exploiter_update_stats(main_exploiter_role: MainExploiterRole) -> None:
    main_exploiter_role.update_stats("draw")
    assert main_exploiter_role.games_played == 1
    assert main_exploiter_role.wins == 0
    assert main_exploiter_role.draws == 1
    assert main_exploiter_role.losses == 0

    for i in range(5):
        main_exploiter_role.update_stats("win")

    for i in range(3):
        main_exploiter_role.update_stats("loss")

    for i in range(2):
        main_exploiter_role.update_stats("draw")

    assert main_exploiter_role.games_played == 11
    assert main_exploiter_role.wins == 5
    assert main_exploiter_role.draws == 3
    assert main_exploiter_role.losses == 3


def test_league_exploiter_update_stats(league_exploiter_role: LeagueExploiterRole) -> None:
    league_exploiter_role.update_stats("loss")
    assert league_exploiter_role.games_played == 1
    assert league_exploiter_role.wins == 0
    assert league_exploiter_role.draws == 0
    assert league_exploiter_role.losses == 1

    for i in range(5):
        league_exploiter_role.update_stats("win")

    for i in range(3):
        league_exploiter_role.update_stats("loss")

    for i in range(2):
        league_exploiter_role.update_stats("draw")

    assert league_exploiter_role.games_played == 11
    assert league_exploiter_role.wins == 5
    assert league_exploiter_role.draws == 2
    assert league_exploiter_role.losses == 4


def test_main_agent_should_snapshot(main_agent_role: MainAgentRole) -> None:
    assert main_agent_role.should_snapshot() is False

    main_agent_role._games_since_snapshot = 10000
    assert main_agent_role.should_snapshot() is True


def test_main_exploiter_should_snapshot(main_exploiter_role: MainExploiterRole) -> None:
    assert main_exploiter_role.should_snapshot() is False


def test_league_exploiter_should_snapshot(league_exploiter_role: LeagueExploiterRole) -> None:
    assert league_exploiter_role.should_snapshot() is False


def test_main_agent_sample_opponent_with_payoff(main_agent_role: MainAgentRole, payoff_matrix: PayOffMatrix) -> None:
    available_opponent_ids = [2, 3, 4, 5]
    main_agent_id = main_agent_role.agent_id

    payoff_matrix.assign_agent_id(main_agent_id)
    for opponent_id in available_opponent_ids:
        payoff_matrix.assign_agent_id(opponent_id)

    opponent_id = main_agent_role.sample_opponent_ids(
        available_opponent_ids, main_agent_id, payoff_matrix)
    assert opponent_id in available_opponent_ids


def test_main_exploiter_sample_opponent_with_payoff(main_exploiter_role: MainExploiterRole, payoff_matrix: PayOffMatrix) -> None:
    available_opponent_ids = [2, 3, 4, 5]
    main_agent_id = main_exploiter_role.agent_id
    opponent_id = main_exploiter_role.sample_opponent_ids(
        available_opponent_ids, main_agent_id, payoff_matrix)
    assert opponent_id == main_agent_id


def test_league_exploiter_sample_opponent_with_payoff(league_exploiter_role: LeagueExploiterRole, payoff_matrix: PayOffMatrix) -> None:
    available_opponent_ids = [2, 3, 4, 5]
    main_agent_id = league_exploiter_role.agent_id

    payoff_matrix.assign_agent_id(main_agent_id)
    for opponent_id in available_opponent_ids:
        payoff_matrix.assign_agent_id(opponent_id)

    opponent_id = league_exploiter_role.sample_opponent_ids(
        available_opponent_ids, main_agent_id, payoff_matrix)
    assert opponent_id in available_opponent_ids


def test_main_agent_sample_opponent_fallback(main_agent_role: MainAgentRole) -> None:
    available_opponent_ids = [2, 3, 4, 5]
    main_agent_id = main_agent_role.agent_id
    opponent_id = main_agent_role.sample_opponent_ids(
        available_opponent_ids, main_agent_id)
    assert opponent_id in available_opponent_ids


def test_main_exploiter_sample_opponent_fallback(main_exploiter_role: MainExploiterRole) -> None:
    available_opponent_ids = [2, 3, 4, 5]
    main_agent_id = main_exploiter_role.agent_id
    opponent_id = main_exploiter_role.sample_opponent_ids(
        available_opponent_ids, main_agent_id)
    assert opponent_id == main_agent_id


def test_league_exploiter_sample_opponent_fallback(league_exploiter_role: LeagueExploiterRole) -> None:
    available_opponent_ids = [2, 3, 4, 5]
    main_agent_id = league_exploiter_role.agent_id
    opponent_id = league_exploiter_role.sample_opponent_ids(
        available_opponent_ids, main_agent_id)
    assert opponent_id in available_opponent_ids


def test_main_exploiter_always_returns_main_id(main_exploiter_role: MainExploiterRole) -> None:
    available_opponent_ids = [2, 3, 4, 5]
    main_agent_id = main_exploiter_role.agent_id
    opponent_id = main_exploiter_role.sample_opponent_ids(
        available_opponent_ids, main_agent_id)
    assert opponent_id == main_agent_id


def test_main_exploiter_should_reset_to_main(main_exploiter_role: MainExploiterRole) -> None:
    # Initially should not reset
    assert main_exploiter_role.should_reset_to_main() is False

    # Simulate games to reach min_games_before_reset
    for _ in range(main_exploiter_role.min_games_before_reset):
        main_exploiter_role.update_stats("win")

    # Win rate is 1.0, should reset
    assert main_exploiter_role.should_reset_to_main() is True

    # Reset stats and check again
    main_exploiter_role.reset_stats()
    assert main_exploiter_role.should_reset_to_main() is False


def test_main_exploiter_reset_stats(main_exploiter_role: MainExploiterRole) -> None:
    for _ in range(5):
        main_exploiter_role.update_stats("win")
    for _ in range(3):
        main_exploiter_role.update_stats("loss")
    for _ in range(2):
        main_exploiter_role.update_stats("draw")

    assert main_exploiter_role.games_played == 10
    assert main_exploiter_role.wins == 5
    assert main_exploiter_role.losses == 3
    assert main_exploiter_role.draws == 2

    main_exploiter_role.reset_stats()

    assert main_exploiter_role.games_played == 0
    assert main_exploiter_role.wins == 0
    assert main_exploiter_role.losses == 0
    assert main_exploiter_role.draws == 0


def test_league_exploiter_snapshot_once(league_exploiter_role: LeagueExploiterRole) -> None:
    # League exploiter should never snapshot
    assert league_exploiter_role.should_snapshot() is False


def test_win_rate_property_main_agent(main_agent_role: MainAgentRole) -> None:
    assert main_agent_role.win_rate == 0.0  # No games played

    main_agent_role.update_stats("win")
    main_agent_role.update_stats("win")
    main_agent_role.update_stats("draw")
    main_agent_role.update_stats("loss")

    # 2 wins + 0.5*1 draw = 2.5, over 4 games = 0.625
    assert main_agent_role.win_rate == pytest.approx(0.625)


def test_main_agent_sample_opponent_empty_list_raises(main_agent_role: MainAgentRole) -> None:
    with pytest.raises(RuntimeError):
        main_agent_role.sample_opponent_ids([], 1)


def test_main_exploiter_win_rate_threshold_edge(main_exploiter_role: MainExploiterRole) -> None:
    # Exactly at threshold
    for _ in range(70):
        main_exploiter_role.update_stats("win")
    for _ in range(30):
        main_exploiter_role.update_stats("loss")

    # 70 wins out of 100 = 0.7 win rate, exactly at threshold
    assert main_exploiter_role.win_rate == pytest.approx(0.7)
    assert main_exploiter_role.should_reset_to_main() is True


def test_main_exploiter_below_threshold_no_reset(main_exploiter_role: MainExploiterRole) -> None:
    for _ in range(69):
        main_exploiter_role.update_stats("win")
    for _ in range(31):
        main_exploiter_role.update_stats("loss")

    assert main_exploiter_role.win_rate < 0.7
    assert main_exploiter_role.should_reset_to_main() is False
