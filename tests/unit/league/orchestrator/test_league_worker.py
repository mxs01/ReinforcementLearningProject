import pytest
import numpy as np

from league.orchestrator.league_worker import LeagueWorker
from league.orchestrator.role_wrapper import AgentRole, MainAgentRole, LeagueExploiterRole

from league.orchestrator.base import Orchestrator
from league.opponent_pool.opponent_pool import OpponentPool
from league.matchmaking import PayOffMatrix, EloScorer, ClassicMatchmaker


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
        role=MainAgentRole(agent_id=main_agent_id)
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


def test_run_episode_returns_transitions(league_worker_main: LeagueWorker, mocker) -> None:
    main_agent_id = 1
    opponent_pool = OpponentPool(max_pool_size=5)
    classic_matchmaker = ClassicMatchmaker(main_agent_id=main_agent_id,
                                           scorer=EloScorer(),
                                           payoff_matrix=PayOffMatrix(
                                               opponent_pool_size=5),
                                           epsilon_pfsp=0)

    mock_orchestrator = mocker.MagicMock()
    mock_orchestrator.get_matchmaker().sample_opponent.return_value = (1, 2)
    mock_orchestrator.get_opponent_pool().get_opponent.return_value = mocker.MagicMock()
    league_worker_main._orchestrator = mock_orchestrator

    result = league_worker_main.run_episode(agent_id=1)

    assert isinstance(result, dict)
    transitions = result["transitions"]
    assert isinstance(transitions, list)
    assert all(hasattr(t, 'state') and hasattr(t, 'action') and hasattr(
        t, 'reward') and hasattr(t, 'next_state') and hasattr(t, 'done') for t in transitions)
    assert len(transitions) == 2


def test_run_episode_returns_transitions_exploiter(league_worker_exploiter: LeagueWorker, mocker) -> None:

    mock_orchestrator = mocker.MagicMock()
    mock_orchestrator.get_matchmaker().sample_opponent.return_value = (1, 2)
    mock_orchestrator.get_opponent_pool().get_opponent.return_value = mocker.MagicMock()
    league_worker_exploiter._orchestrator = mock_orchestrator

    result = league_worker_exploiter.run_episode(agent_id=1)

    assert isinstance(result, dict)
    transitions = result["transitions"]
    assert isinstance(transitions, list)
    assert all(hasattr(t, 'state') and hasattr(t, 'action') and hasattr(
        t, 'reward') and hasattr(t, 'next_state') and hasattr(t, 'done') for t in transitions)
    assert len(transitions) == 2


def test_run_episode_returns_transitions_league_exploiter(league_worker_exploiter: LeagueWorker, mocker) -> None:

    mock_orchestrator = mocker.MagicMock()
    mock_orchestrator.get_matchmaker().sample_opponent.return_value = (1, 2)
    mock_orchestrator.get_opponent_pool().get_opponent.return_value = mocker.MagicMock()
    league_worker_exploiter._orchestrator = mock_orchestrator

    result = league_worker_exploiter.run_episode(agent_id=1)

    assert isinstance(result, dict)
    transitions = result["transitions"]
    assert isinstance(transitions, list)
    assert all(hasattr(t, 'state') and hasattr(t, 'action') and hasattr(
        t, 'reward') and hasattr(t, 'next_state') and hasattr(t, 'done') for t in transitions)
    assert len(transitions) == 2
