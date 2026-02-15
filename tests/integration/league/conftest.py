"""
Shared fixtures for league integration tests.
"""

from typing import Callable
from unittest.mock import MagicMock

import numpy as np
import pytest
from pytest_mock import MockerFixture

from agents.SAC import SACAgent
from configs.agents import SACAgentConfig

from league.opponent_pool import OpponentPool
from league.matchmaking import PayOffMatrix, EloScorer, ClassicMatchmaker
from league.orchestrator.base import Orchestrator


@pytest.fixture(scope="function")
def sac_config() -> SACAgentConfig:
    """Minimal SAC configuration for testing."""
    return SACAgentConfig(
        agent_mode="SAC",
        agent_filename="test_agent",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
    )


@pytest.fixture(scope="function")
def create_sac_agent(sac_config: SACAgentConfig) -> Callable[[], SACAgent]:
    """Factory fixture to create multiple SAC agents."""

    def _create() -> SACAgent:
        return SACAgent(
            agent_config=sac_config,
            state_dim=(18,),
            action_dim=(4,),
            train_env=None,
            eval_env=None,
        )

    return _create


@pytest.fixture(scope="function")
def opponent_pool() -> OpponentPool:
    """OpponentPool with capacity for integration tests."""
    return OpponentPool(max_pool_size=10)


@pytest.fixture(scope="function")
def payoff_matrix() -> PayOffMatrix:
    """PayOffMatrix matching opponent pool size."""
    return PayOffMatrix(opponent_pool_size=10)


@pytest.fixture(scope="function")
def elo_scorer() -> EloScorer:
    """EloScorer with default settings."""
    return EloScorer(initial_elo=1000.0, k_factor=32.0)


@pytest.fixture(scope="function")
def matchmaker(elo_scorer: EloScorer, payoff_matrix: PayOffMatrix) -> ClassicMatchmaker:
    """ClassicMatchmaker with main_agent_id=0."""
    main_agent_id = 0
    payoff_matrix.assign_agent_id(main_agent_id)
    elo_scorer.add_agent(main_agent_id)
    mm = ClassicMatchmaker(
        main_agent_id=main_agent_id,
        scorer=elo_scorer,
        payoff_matrix=payoff_matrix,
        epsilon_pfsp=0.8,
    )
    mm.set_main_agent_id(main_agent_id)
    return mm


@pytest.fixture(scope="function")
def orchestrator(opponent_pool: OpponentPool, matchmaker: ClassicMatchmaker) -> Orchestrator:
    """Full orchestrator with connected components."""
    return Orchestrator(opponent_pool=opponent_pool, matchmaker=matchmaker)


@pytest.fixture(scope="function")
def mock_hockey_env(mocker: MockerFixture) -> MagicMock:
    """Mock HockeyEnv that simulates a 2-step episode.

    With action_repeats=2 (default), each action results in 2 env.step() calls.
    So 2 transitions = 4 step() calls total.
    """
    mock_env = mocker.MagicMock()
    mock_env.reset.return_value = (np.zeros((18,)), {})
    mock_env.obs_agent_two.return_value = np.zeros((18,))
    mock_env.get_reward_agent_two.return_value = 0.0
    mock_env.get_info_agent_two.return_value = None
    # 4 step calls: 2 actions × 2 action_repeats
    mock_env.step.side_effect = [
        (np.zeros((18,)), 0.5, False, False, {}),    # action 1, repeat 1
        (np.zeros((18,)), 0.5, False, False, {}),    # action 1, repeat 2
        (np.zeros((18,)), 0.5, False, False, {}),    # action 2, repeat 1
        # action 2, repeat 2 (terminal)
        (np.zeros((18,)), 0.5, True, False, {"winner": 1}),
    ]
    return mock_env


@pytest.fixture(scope="function")
def mock_hockey_env_long(mocker: MockerFixture) -> MagicMock:
    """Mock HockeyEnv that simulates a longer episode (10 steps)."""
    mock_env = mocker.MagicMock()
    mock_env.reset.return_value = (np.zeros((18,)), {})
    mock_env.obs_agent_two.return_value = np.zeros((18,))
    mock_env.get_reward_agent_two.return_value = -0.1
    mock_env.get_info_agent_two.return_value = None

    step_results = [(np.zeros((18,)), 0.1, False, False, {}) for _ in range(9)]
    step_results.append((np.zeros((18,)), 1.0, True, False, {"winner": 1}))
    mock_env.step.side_effect = step_results
    return mock_env
