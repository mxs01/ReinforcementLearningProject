"""
Shared fixtures for league unit tests.
"""

from unittest.mock import MagicMock

import numpy as np
import pytest
from pytest_mock import MockerFixture

from agents.SAC import SACAgent
from configs.agents import SACAgentConfig

from league.opponent_pool.opponent_pool import OpponentPool
from league.matchmaking.payoff_matrix import PayOffMatrix
from league.matchmaking.elo_scorer import EloScorer
from league.matchmaking.matchmaker import ClassicMatchmaker
from league.orchestrator.role_wrapper import MainAgentRole, MainExploiterRole, LeagueExploiterRole


# ============================================================================
# Agent Fixtures
# ============================================================================


@pytest.fixture(scope="function")
def sac_config() -> SACAgentConfig:
    """Minimal SAC configuration for testing."""
    return SACAgentConfig(
        agent_mode="SAC",
        agent_filename="test",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
    )


@pytest.fixture(scope="function")
def sac_agent(sac_config: SACAgentConfig) -> SACAgent:
    """SAC agent for testing."""
    return SACAgent(
        agent_config=sac_config,
        state_dim=(16,),
        action_dim=(4,),
        train_env=None,
        eval_env=None,
    )


# ============================================================================
# Matchmaking Fixtures
# ============================================================================


@pytest.fixture(scope="function")
def payoff_matrix() -> PayOffMatrix:
    """PayOffMatrix with default pool size of 5."""
    return PayOffMatrix(opponent_pool_size=5)


@pytest.fixture(scope="function")
def elo_scorer() -> EloScorer:
    """EloScorer with default settings."""
    return EloScorer(initial_elo=1000.0, k_factor=32.0)


@pytest.fixture(scope="function")
def matchmaker(payoff_matrix: PayOffMatrix, elo_scorer: EloScorer) -> ClassicMatchmaker:
    """ClassicMatchmaker with main_agent_id=1 and two opponents registered."""
    main_agent_id = 1
    # Register the main agent in the payoff matrix and elo scorer before creating the matchmaker
    payoff_matrix.assign_agent_id(main_agent_id)
    elo_scorer.add_agent(main_agent_id)
    matchmkr = ClassicMatchmaker(
        main_agent_id=main_agent_id,
        scorer=elo_scorer,
        payoff_matrix=payoff_matrix,
        epsilon_pfsp=0.8,
    )
    # Set the main agent in the payoff matrix for PFSP sampling
    matchmkr.set_main_agent_id(main_agent_id)
    matchmkr.get_payoff_matrix().assign_agent_id(2)
    matchmkr.get_payoff_matrix().assign_agent_id(3)
    matchmkr.get_elo_scorer().add_agent(2)
    matchmkr.get_elo_scorer().add_agent(3)
    return matchmkr


# ============================================================================
# Opponent Pool Fixtures
# ============================================================================


@pytest.fixture(scope="function")
def opponent_pool() -> OpponentPool:
    """OpponentPool with capacity 15."""
    return OpponentPool(max_pool_size=15)


@pytest.fixture(scope="function")
def opponent_pool_small() -> OpponentPool:
    """OpponentPool with smaller capacity 5."""
    return OpponentPool(max_pool_size=5)


# ============================================================================
# Role Fixtures
# ============================================================================


@pytest.fixture(scope="function")
def main_agent_role() -> MainAgentRole:
    """MainAgentRole with agent_id=1."""
    return MainAgentRole(agent_id=1)


@pytest.fixture(scope="function")
def main_exploiter_role() -> MainExploiterRole:
    """MainExploiterRole with agent_id=1."""
    return MainExploiterRole(agent_id=1)


@pytest.fixture(scope="function")
def league_exploiter_role() -> LeagueExploiterRole:
    """LeagueExploiterRole with agent_id=1."""
    return LeagueExploiterRole(agent_id=1)


# ============================================================================
# Environment Mock Fixtures
# ============================================================================


@pytest.fixture(scope="function")
def mock_hockey_env(mocker: MockerFixture) -> MagicMock:
    """Mock HockeyEnv that simulates a 2-step episode with main agent winning.

    With action_repeats=2 (default), each action results in 2 env.step() calls.
    So 2 transitions = 4 step() calls total.
    """
    mock_env = mocker.MagicMock()
    mock_env.reset.return_value = (np.zeros((10,)), {})
    mock_env.obs_agent_two.return_value = np.zeros((10,))
    mock_env.get_reward_agent_two.return_value = 0.0
    mock_env.get_info_agent_two.return_value = None
    # 4 step calls: 2 actions × 2 action_repeats
    mock_env.step.side_effect = [
        (np.zeros((10,)), 0.5, False, False, {}),  # action 1, repeat 1
        (np.zeros((10,)), 0.5, False, False, {}),  # action 1, repeat 2
        (np.zeros((10,)), 0.5, False, False, {}),  # action 2, repeat 1
        # action 2, repeat 2 (terminal)
        (np.zeros((10,)), 0.5, True, False, {}),
    ]
    return mock_env


# ============================================================================
# Orchestrator Mock Fixtures
# ============================================================================


@pytest.fixture(scope="function")
def mock_orchestrator(mocker: MockerFixture) -> MagicMock:
    """Fully mocked orchestrator with agent mocks."""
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
