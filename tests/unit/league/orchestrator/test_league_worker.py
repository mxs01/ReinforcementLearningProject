import pytest
import numpy as np

from league.orchestrator.league_worker import LeagueWorker
from league.orchestrator.role_wrapper import MainAgentRole, MainExploiterRole, LeagueExploiterRole

from league.orchestrator.base import Orchestrator
from league.opponent_pool.opponent_pool import OpponentPool
from league.matchmaking import PayOffMatrix, EloScorer, ClassicMatchmaker


@pytest.fixture(scope="function")
def mock_orchestrator(mocker):
    agent_main = mocker.MagicMock()
    agent_main.select_action.return_value = np.zeros(4)
    agent_main._set_model_to_eval.return_value = None

    agent_opp = mocker.MagicMock()
    agent_opp.select_action.return_value = np.zeros(4)
    agent_opp._set_model_to_eval.return_value = None

    matchmaker = mocker.MagicMock()
    matchmaker.sample_opponent.return_value = (1, 2)

    opponent_pool = mocker.MagicMock()
    opponent_pool.get_opponent.side_effect = [agent_main, agent_opp]

    orchestrator = mocker.MagicMock()
    orchestrator.get_matchmaker.return_value = matchmaker
    orchestrator.get_opponent_pool.return_value = opponent_pool
    orchestrator.snapshot = mocker.MagicMock()
    orchestrator._process_game_result = mocker.MagicMock()
    return orchestrator


@pytest.fixture(scope="function")
def league_worker_main(mocker) -> LeagueWorker:
    opponent_pool = OpponentPool(max_pool_size=5)
    main_agent_id = 1
    classic_matchmaker = ClassicMatchmaker(main_agent_id=main_agent_id,
                                           scorer=EloScorer(),
                                           payoff_matrix=PayOffMatrix(
                                               opponent_pool_size=5),
                                           epsilon_pfsp=0)

    mock_env = mocker.MagicMock()
    mock_env.reset.return_value = (np.zeros((10,)), {})  # Example state shape
    mock_env.obs_agent_two.return_value = np.zeros((10,))
    mock_env.get_reward_agent_two.return_value = 0.0
    mock_env.get_info_agent_two.return_value = None
    mock_env.step.side_effect = [
        (np.zeros((10,)), 1.0, False, False, {}),
        (np.zeros((10,)), 1.0, True, False, {}),
    ]

    return LeagueWorker(
        orchestrator=Orchestrator(
            opponent_pool=opponent_pool, matchmaker=classic_matchmaker),
        env=mock_env,
        role=MainAgentRole(agent_id=main_agent_id, snapshot_interval=1)
    )


@pytest.fixture(scope="function")
def league_worker_exploiter(mocker) -> LeagueWorker:
    opponent_pool = OpponentPool(max_pool_size=5)
    main_agent_id = 1
    classic_matchmaker = ClassicMatchmaker(main_agent_id=main_agent_id,
                                           scorer=EloScorer(),
                                           payoff_matrix=PayOffMatrix(
                                               opponent_pool_size=5),
                                           epsilon_pfsp=0)

    mock_env = mocker.MagicMock()
    mock_env.reset.return_value = (np.zeros((10,)), {})
    mock_env.obs_agent_two.return_value = np.zeros((10,))
    mock_env.get_reward_agent_two.return_value = 0.0
    mock_env.get_info_agent_two.return_value = None
    mock_env.step.side_effect = [
        (np.zeros((10,)), 1.0, False, False, {}),
        (np.zeros((10,)), 1.0, True, False, {}),
    ]
    return LeagueWorker(
        orchestrator=Orchestrator(
            opponent_pool=opponent_pool, matchmaker=classic_matchmaker),
        env=mock_env,
        role=LeagueExploiterRole(agent_id=0)
    )


@pytest.fixture(scope="function")
def league_worker_main_exploiter(mocker) -> LeagueWorker:
    opponent_pool = OpponentPool(max_pool_size=5)
    main_agent_id = 1
    classic_matchmaker = ClassicMatchmaker(main_agent_id=main_agent_id,
                                           scorer=EloScorer(),
                                           payoff_matrix=PayOffMatrix(
                                               opponent_pool_size=5),
                                           epsilon_pfsp=0)

    mock_env = mocker.MagicMock()
    mock_env.reset.return_value = (np.zeros((10,)), {})
    mock_env.obs_agent_two.return_value = np.zeros((10,))
    mock_env.get_reward_agent_two.return_value = 0.0
    mock_env.get_info_agent_two.return_value = None
    mock_env.step.side_effect = [
        (np.zeros((10,)), 1.0, False, False, {}),
        (np.zeros((10,)), 1.0, True, False, {}),
    ]
    return LeagueWorker(
        orchestrator=Orchestrator(
            opponent_pool=opponent_pool, matchmaker=classic_matchmaker),
        env=mock_env,
        role=MainExploiterRole(agent_id=0)
    )


def test_run_episode_returns_transitions(league_worker_main: LeagueWorker, mock_orchestrator) -> None:
    league_worker_main._orchestrator = mock_orchestrator

    result = league_worker_main.run_episode(agent_id=1)

    assert isinstance(result, dict)
    transitions = result["transitions"]
    assert isinstance(transitions, list)
    assert all(hasattr(t, 'state') and hasattr(t, 'action') and hasattr(
        t, 'reward') and hasattr(t, 'next_state') and hasattr(t, 'done') for t in transitions)
    assert len(transitions) == 2


def test_run_episode_returns_transitions_exploiter(league_worker_exploiter: LeagueWorker, mock_orchestrator) -> None:
    league_worker_exploiter._orchestrator = mock_orchestrator

    result = league_worker_exploiter.run_episode(agent_id=1)

    assert isinstance(result, dict)
    transitions = result["transitions"]
    assert isinstance(transitions, list)
    assert all(hasattr(t, 'state') and hasattr(t, 'action') and hasattr(
        t, 'reward') and hasattr(t, 'next_state') and hasattr(t, 'done') for t in transitions)
    assert len(transitions) == 2


def test_run_episode_returns_transitions_league_exploiter(league_worker_exploiter: LeagueWorker, mock_orchestrator) -> None:
    league_worker_exploiter._orchestrator = mock_orchestrator

    result = league_worker_exploiter.run_episode(agent_id=1)

    assert isinstance(result, dict)
    transitions = result["transitions"]
    assert isinstance(transitions, list)
    assert all(hasattr(t, 'state') and hasattr(t, 'action') and hasattr(
        t, 'reward') and hasattr(t, 'next_state') and hasattr(t, 'done') for t in transitions)
    assert len(transitions) == 2


def test_run_episode_triggers_snapshot_main(league_worker_main: LeagueWorker, mock_orchestrator, mocker) -> None:
    league_worker_main._orchestrator = mock_orchestrator
    # Force snapshot condition for the main role
    league_worker_main.get_role().should_snapshot = mocker.MagicMock(return_value=True)

    league_worker_main.run_episode(agent_id=1)

    mock_orchestrator.snapshot.assert_called_once_with(
        league_worker_main.get_role().agent_id)


def test_score_accumulation(league_worker_main: LeagueWorker, mock_orchestrator) -> None:
    league_worker_main._orchestrator = mock_orchestrator

    result = league_worker_main.run_episode(agent_id=1)

    # Since each step returns a reward of 1.0, total score should be 2.0
    assert result["score_main"] == 2.0
    assert result["score_opponent"] == 0.0  # Opponent reward is mocked to 0.0


def test_score_accumulation_exploiter(league_worker_exploiter: LeagueWorker, mock_orchestrator) -> None:
    league_worker_exploiter._orchestrator = mock_orchestrator

    result = league_worker_exploiter.run_episode(agent_id=1)

    # Since each step returns a reward of 1.0, total score should be 2.0
    assert result["score_main"] == 2.0
    assert result["score_opponent"] == 0.0  # Opponent reward is mocked to 0.0


def test_score_accumulation_league_exploiter(league_worker_exploiter: LeagueWorker, mock_orchestrator) -> None:
    league_worker_exploiter._orchestrator = mock_orchestrator

    result = league_worker_exploiter.run_episode(agent_id=1)

    # Since each step returns a reward of 1.0, total score should be 2.0
    assert result["score_main"] == 2.0
    assert result["score_opponent"] == 0.0  # Opponent reward is mocked to 0.0


def test_run_episode_updates_role_stats(league_worker_main: LeagueWorker, mock_orchestrator) -> None:
    league_worker_main._orchestrator = mock_orchestrator

    role = league_worker_main.get_role()
    assert role is not None
    initial_games_played = role.games_played

    league_worker_main.run_episode(agent_id=1)

    assert role.games_played == initial_games_played + 1


def test_run_episode_updates_role_stats_exploiter(league_worker_exploiter: LeagueWorker, mock_orchestrator) -> None:
    league_worker_exploiter._orchestrator = mock_orchestrator

    role = league_worker_exploiter.get_role()
    assert role is not None
    initial_games_played = role.games_played

    league_worker_exploiter.run_episode(agent_id=1)

    assert role.games_played == initial_games_played + 1


def test_run_episode_updates_role_stats_league_exploiter(league_worker_exploiter: LeagueWorker, mock_orchestrator) -> None:
    league_worker_exploiter._orchestrator = mock_orchestrator

    role = league_worker_exploiter.get_role()
    assert role is not None
    initial_games_played = role.games_played

    league_worker_exploiter.run_episode(agent_id=1)

    assert role.games_played == initial_games_played + 1


def test_run_episode_contract_main(league_worker_main: LeagueWorker, mock_orchestrator) -> None:
    league_worker_main._orchestrator = mock_orchestrator
    role = league_worker_main.get_role()
    assert role is not None

    result = league_worker_main.run_episode(agent_id=1)

    assert set(result.keys()) == {
        "winner",
        "score_main",
        "score_opponent",
        "steps",
        "transitions",
        "snapshot_taken",
        "main_id",
        "opponent_id",
    }
    assert result["main_id"] == 1
    assert result["opponent_id"] == 2
    assert result["steps"] == 2
    assert result["score_main"] == 2.0
    assert result["score_opponent"] == 0.0
    assert result["snapshot_taken"] is False

    transitions = result["transitions"]
    assert len(transitions) == 2
    assert transitions[-1].done is True

    mock_orchestrator.get_matchmaker.return_value.sample_opponent.assert_called_once_with(
        role.role)
    assert mock_orchestrator.get_opponent_pool.return_value.get_opponent.call_count == 2
    mock_orchestrator._process_game_result.assert_called_once_with(
        main_agent_id=1,
        opponent_agent_id=2,
        score_agent_a=2.0,
        score_agent_b=0.0,
    )


def test_run_episode_contract_main_exploiter(league_worker_main_exploiter: LeagueWorker, mock_orchestrator) -> None:
    league_worker_main_exploiter._orchestrator = mock_orchestrator
    role = league_worker_main_exploiter.get_role()
    assert role is not None

    result = league_worker_main_exploiter.run_episode(agent_id=1)

    assert set(result.keys()) == {
        "winner",
        "score_main",
        "score_opponent",
        "steps",
        "transitions",
        "snapshot_taken",
        "main_id",
        "opponent_id",
    }
    assert result["main_id"] == 1
    assert result["opponent_id"] == 2
    assert result["steps"] == 2
    assert result["score_main"] == 2.0
    assert result["score_opponent"] == 0.0
    assert result["snapshot_taken"] is False

    transitions = result["transitions"]
    assert len(transitions) == 2
    assert transitions[-1].done is True

    mock_orchestrator.get_matchmaker.return_value.sample_opponent.assert_called_once_with(
        role.role)
    assert mock_orchestrator.get_opponent_pool.return_value.get_opponent.call_count == 2
    mock_orchestrator._process_game_result.assert_called_once_with(
        main_agent_id=1,
        opponent_agent_id=2,
        score_agent_a=2.0,
        score_agent_b=0.0,
    )


def test_run_episode_contract_league_exploiter(league_worker_exploiter: LeagueWorker, mock_orchestrator) -> None:
    league_worker_exploiter._orchestrator = mock_orchestrator
    role = league_worker_exploiter.get_role()
    assert role is not None

    result = league_worker_exploiter.run_episode(agent_id=1)

    assert set(result.keys()) == {
        "winner",
        "score_main",
        "score_opponent",
        "steps",
        "transitions",
        "snapshot_taken",
        "main_id",
        "opponent_id",
    }
    assert result["main_id"] == 1
    assert result["opponent_id"] == 2
    assert result["steps"] == 2
    assert result["score_main"] == 2.0
    assert result["score_opponent"] == 0.0
    assert result["snapshot_taken"] is False

    transitions = result["transitions"]
    assert len(transitions) == 2
    assert transitions[-1].done is True

    mock_orchestrator.get_matchmaker.return_value.sample_opponent.assert_called_once_with(
        role.role)
    assert mock_orchestrator.get_opponent_pool.return_value.get_opponent.call_count == 2
    mock_orchestrator._process_game_result.assert_called_once_with(
        main_agent_id=1,
        opponent_agent_id=2,
        score_agent_a=2.0,
        score_agent_b=0.0,
    )


def test_run_episode_with_truncated(mocker) -> None:
    """Test that episode ends correctly when truncated=True instead of done=True"""
    opponent_pool = OpponentPool(max_pool_size=5)
    main_agent_id = 1
    classic_matchmaker = ClassicMatchmaker(main_agent_id=main_agent_id,
                                           scorer=EloScorer(),
                                           payoff_matrix=PayOffMatrix(
                                               opponent_pool_size=5),
                                           epsilon_pfsp=0)

    mock_env = mocker.MagicMock()
    mock_env.reset.return_value = (np.zeros((10,)), {})
    mock_env.obs_agent_two.return_value = np.zeros((10,))
    mock_env.get_reward_agent_two.return_value = 0.0
    mock_env.get_info_agent_two.return_value = None
    # Episode ends via truncation, not termination
    mock_env.step.side_effect = [
        (np.zeros((10,)), 1.0, False, False, {}),
        (np.zeros((10,)), 1.0, False, True, {}),  # truncated=True
    ]

    league_worker = LeagueWorker(
        orchestrator=Orchestrator(
            opponent_pool=opponent_pool, matchmaker=classic_matchmaker),
        env=mock_env,
        role=MainAgentRole(agent_id=main_agent_id, snapshot_interval=1000)
    )

    agent_main = mocker.MagicMock()
    agent_main.select_action.return_value = np.zeros(4)
    agent_main._set_model_to_eval.return_value = None
    agent_opp = mocker.MagicMock()
    agent_opp.select_action.return_value = np.zeros(4)
    agent_opp._set_model_to_eval.return_value = None

    mock_orchestrator = mocker.MagicMock()
    mock_orchestrator.get_matchmaker.return_value.sample_opponent.return_value = (
        1, 2)
    mock_orchestrator.get_opponent_pool.return_value.get_opponent.side_effect = [
        agent_main, agent_opp]
    mock_orchestrator._process_game_result = mocker.MagicMock()
    league_worker._orchestrator = mock_orchestrator

    result = league_worker.run_episode(agent_id=1)

    assert result["steps"] == 2
    # Last transition should have done=True even if episode ended via truncation
    assert result["transitions"][-1].done is True


def test_run_episode_with_negative_rewards(mocker) -> None:
    """Test score accumulation with negative rewards"""
    opponent_pool = OpponentPool(max_pool_size=5)
    main_agent_id = 1
    classic_matchmaker = ClassicMatchmaker(main_agent_id=main_agent_id,
                                           scorer=EloScorer(),
                                           payoff_matrix=PayOffMatrix(
                                               opponent_pool_size=5),
                                           epsilon_pfsp=0)

    mock_env = mocker.MagicMock()
    mock_env.reset.return_value = (np.zeros((10,)), {})
    mock_env.obs_agent_two.return_value = np.zeros((10,))
    mock_env.get_reward_agent_two.return_value = 2.0  # Opponent wins
    mock_env.get_info_agent_two.return_value = None
    mock_env.step.side_effect = [
        (np.zeros((10,)), -1.0, False, False, {}),  # Main agent loses
        (np.zeros((10,)), -1.0, True, False, {}),   # Main agent loses
    ]

    league_worker = LeagueWorker(
        orchestrator=Orchestrator(
            opponent_pool=opponent_pool, matchmaker=classic_matchmaker),
        env=mock_env,
        role=MainAgentRole(agent_id=main_agent_id, snapshot_interval=1000)
    )

    agent_main = mocker.MagicMock()
    agent_main.select_action.return_value = np.zeros(4)
    agent_main._set_model_to_eval.return_value = None
    agent_opp = mocker.MagicMock()
    agent_opp.select_action.return_value = np.zeros(4)
    agent_opp._set_model_to_eval.return_value = None

    mock_orchestrator = mocker.MagicMock()
    mock_orchestrator.get_matchmaker.return_value.sample_opponent.return_value = (
        1, 2)
    mock_orchestrator.get_opponent_pool.return_value.get_opponent.side_effect = [
        agent_main, agent_opp]
    mock_orchestrator._process_game_result = mocker.MagicMock()
    league_worker._orchestrator = mock_orchestrator

    result = league_worker.run_episode(agent_id=1)

    assert result["score_main"] == -2.0  # Sum of -1.0 + -1.0
    assert result["score_opponent"] == 4.0  # Sum of 2.0 + 2.0
