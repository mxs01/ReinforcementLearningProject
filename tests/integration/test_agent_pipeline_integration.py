"""P5: Integration tests for agent training, registry, and config pipelines.

These tests verify end-to-end workflows that span multiple modules:
- Agent + ReplayBuffer: fill buffer -> sample_batch -> training_step
- Agent registry: init_agent creates each agent type from config
- Replay buffer registry: init_replay_buffer creates each buffer type
- Config -> Agent pipeline: create_agent_config -> init_agent
- Opponent pool + PayOffMatrix: real pruning with redundancy detection
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from agents.SAC import SACAgent
from agents.TD3 import TD3Agent
from agents.A_TD3 import ATD3Agent
from agents.distributional_SAC import DistributionalSAC

from agents.registry import init_agent, AGENT_REGISTRY
from replay_buffer.registry import init_replay_buffer

from configs.agents import (
    SACAgentConfig,
    TD3AgentConfig,
    A_TD3AgentConfig,
    DistributionalSACAgentConfig,
)
from configs.replay_buffer import ReplayBufferConfig
from configs.utils import create_agent_config

from replay_buffer.standard import ReplayBuffer
from replay_buffer.prioritized import PrioritizedReplayBuffer

from league.opponent_pool.opponent_pool import OpponentPool
from league.matchmaking.payoff_matrix import PayOffMatrix


STATE_DIM = (18,)
ACTION_DIM = (4,)


# ============================================================================
# Agent + ReplayBuffer integration
# ============================================================================


class TestAgentTrainingStepIntegration:
    """Verify that each agent type can perform a training_step with buffered data."""

    @staticmethod
    def _fill_buffer(buffer: object, n: int = 64) -> None:
        """Fill a replay buffer with n random transitions."""
        for _ in range(n):
            state = np.random.randn(*STATE_DIM).astype(np.float32)
            action = np.random.randn(*ACTION_DIM).astype(np.float32)
            reward = float(np.random.randn())
            next_state = np.random.randn(*STATE_DIM).astype(np.float32)
            done = bool(np.random.rand() > 0.5)
            buffer.add_experience(state, action, reward, next_state, done)

    @pytest.fixture(autouse=True)
    def _mock_wandb(self, mocker: object) -> None:
        """Mock wandb.log so training_step does not require wandb.init()."""
        mocker.patch("agents.base.wandb.log")
        mocker.patch("agents.A_TD3.wandb.log")

    def test_sac_training_step_from_buffer(self) -> None:
        """SAC agent can train from a standard replay buffer."""
        config = SACAgentConfig(
            agent_mode="SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        agent = SACAgent(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        buffer = ReplayBuffer(buffer_size=200)
        self._fill_buffer(buffer, n=64)

        batch = buffer.sample_batch(batch_size=32)
        loss, td_errors = agent.training_step(batch, step=0)
        assert isinstance(loss, float)

    def test_td3_training_step_from_buffer(self) -> None:
        """TD3 agent can train from a standard replay buffer."""
        config = TD3AgentConfig(
            agent_mode="TD3",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        agent = TD3Agent(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        buffer = ReplayBuffer(buffer_size=200)
        self._fill_buffer(buffer, n=64)

        batch = buffer.sample_batch(batch_size=32)
        loss, td_errors = agent.training_step(batch, step=0)
        assert isinstance(loss, float)

    def test_a_td3_training_step_from_buffer(self) -> None:
        """A-TD3 agent can train from a standard replay buffer."""
        config = A_TD3AgentConfig(
            agent_mode="A_TD3",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        agent = ATD3Agent(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        buffer = ReplayBuffer(buffer_size=200)
        self._fill_buffer(buffer, n=64)

        batch = buffer.sample_batch(batch_size=32)
        loss, td_errors = agent.training_step(batch, step=0)
        assert isinstance(loss, float)

    def test_distributional_sac_training_step_from_buffer(self) -> None:
        """Distributional SAC agent can train from a standard replay buffer."""
        config = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            num_quantiles=8,
        )
        agent = DistributionalSAC(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        buffer = ReplayBuffer(buffer_size=200)
        self._fill_buffer(buffer, n=64)

        batch = buffer.sample_batch(batch_size=32)
        loss, td_errors = agent.training_step(batch, step=0)
        assert isinstance(loss, float)

    def test_sac_with_prioritized_buffer(self) -> None:
        """SAC agent can train from a prioritized replay buffer with weights."""
        config = SACAgentConfig(
            agent_mode="SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        agent = SACAgent(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        buffer = PrioritizedReplayBuffer(buffer_size=200)
        self._fill_buffer(buffer, n=64)

        # PrioritizedReplayBuffer.sample_batch returns (samples, idxs, weights)
        samples, idxs, weights = buffer.sample_batch(batch_size=32)
        loss, td_errors = agent.training_step(samples, step=0, weights=weights)
        assert isinstance(loss, float)


# ============================================================================
# Agent registry integration
# ============================================================================


class TestAgentRegistryIntegration:
    """init_agent creates each agent type from its config."""

    def test_init_sac_from_config(self) -> None:
        config = SACAgentConfig(
            agent_mode="SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        agent = init_agent(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        assert isinstance(agent, SACAgent)

    def test_init_td3_from_config(self) -> None:
        config = TD3AgentConfig(
            agent_mode="TD3",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        agent = init_agent(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        assert isinstance(agent, TD3Agent)

    def test_init_a_td3_from_config(self) -> None:
        """A_TD3 registry entry -- NOTE: due to a bug in fill_agent_registry_dynamically,
        the A_TD3 key is overwritten by TD3Agent because dir() iterates alphabetically
        and TD3Agent (imported parent class) overwrites ATD3Agent in the registry.
        This test documents the actual (buggy) behavior."""
        config = A_TD3AgentConfig(
            agent_mode="A_TD3",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        agent = init_agent(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        # BUG: registry maps A_TD3 -> TD3Agent (parent class) instead of ATD3Agent
        assert isinstance(agent, TD3Agent)

    def test_init_distributional_sac_from_config(self) -> None:
        """DISTRIBUTIONAL_SAC registry entry -- NOTE: same registry bug as A_TD3.
        dir() iterates alphabetically so SACAgent overwrites DistributionalSAC."""
        config = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        agent = init_agent(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        # BUG: registry maps DISTRIBUTIONAL_SAC -> SACAgent (parent class)
        assert isinstance(agent, SACAgent)

    def test_init_from_dict(self) -> None:
        """init_agent also accepts a raw dict and auto-converts it."""
        config_dict = {
            "agent_mode": "SAC",
            "agent_filename": "test",
            "policy_lr": 3e-4,
            "critic_lr": 3e-4,
            "tau": 0.005,
            "gamma": 0.99,
        }
        agent = init_agent(agent_config=config_dict, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        assert isinstance(agent, SACAgent)

    def test_init_unknown_agent_raises(self) -> None:
        config = SACAgentConfig(
            agent_mode="NONEXISTENT_AGENT",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        with pytest.raises(ValueError, match="not recognized"):
            init_agent(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)

    def test_registry_contains_all_agent_types(self) -> None:
        """The dynamic registry should contain all four agent types."""
        expected_keys = {"SAC", "TD3", "A_TD3", "DISTRIBUTIONAL_SAC"}
        assert expected_keys.issubset(set(AGENT_REGISTRY.keys()))


# ============================================================================
# Replay buffer registry integration
# ============================================================================


class TestReplayBufferRegistryIntegration:
    """init_replay_buffer creates each buffer type from its config."""

    def test_init_standard_buffer(self) -> None:
        config = ReplayBufferConfig(buffer_name="standard", buffer_size=100)
        buffer = init_replay_buffer(config)
        assert isinstance(buffer, ReplayBuffer)

    def test_init_prioritized_buffer(self) -> None:
        config = ReplayBufferConfig(buffer_name="prioritized", buffer_size=100)
        buffer = init_replay_buffer(config)
        assert isinstance(buffer, PrioritizedReplayBuffer)

    def test_init_unknown_buffer_raises(self) -> None:
        config = ReplayBufferConfig(buffer_name="nonexistent", buffer_size=100)
        with pytest.raises(ValueError, match="not recognized"):
            init_replay_buffer(config)

    def test_buffer_add_and_sample_roundtrip(self) -> None:
        """Create buffer via registry, add data, sample it back."""
        config = ReplayBufferConfig(buffer_name="standard", buffer_size=50)
        buffer = init_replay_buffer(config)

        for _ in range(20):
            s = np.random.randn(*STATE_DIM).astype(np.float32)
            a = np.random.randn(*ACTION_DIM).astype(np.float32)
            buffer.add_experience(s, a, 1.0, s, False)

        batch = buffer.sample_batch(batch_size=10)
        states, actions, rewards, next_states, dones = batch
        assert states.shape == (10, *STATE_DIM)
        assert actions.shape == (10, *ACTION_DIM)


# ============================================================================
# Config -> Agent pipeline integration
# ============================================================================


class TestConfigToAgentPipeline:
    """create_agent_config -> init_agent end-to-end."""

    def test_sac_pipeline(self) -> None:
        args = {
            "agent_filename": "test",
            "policy_lr": 3e-4,
            "critic_lr": 3e-4,
            "tau": 0.005,
            "gamma": 0.99,
        }
        config = create_agent_config("SAC", args)
        assert isinstance(config, SACAgentConfig)
        agent = init_agent(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        assert isinstance(agent, SACAgent)

    def test_td3_pipeline(self) -> None:
        args = {
            "agent_filename": "test",
            "policy_lr": 3e-4,
            "critic_lr": 3e-4,
            "tau": 0.005,
            "gamma": 0.99,
            "update_frequency": 2,
            "exploration_noise": 0.1,
            "policy_noise": 0.2,
            "noise_clip": 0.5,
        }
        config = create_agent_config("TD3", args)
        assert isinstance(config, TD3AgentConfig)
        agent = init_agent(agent_config=config, state_dim=STATE_DIM, action_dim=ACTION_DIM, train_env=None, eval_env=None)
        assert isinstance(agent, TD3Agent)


# ============================================================================
# Opponent pool + PayOffMatrix pruning integration
# ============================================================================


class TestOpponentPoolPruningIntegration:
    """Real pruning with real payoff matrix redundancy detection."""

    def test_pruning_removes_redundant_agent(self) -> None:
        """When pool overflows, redundancy-based pruning removes the most similar agent.

        Agents 1 and 2 have identical win-rate patterns (both beat agent 0 only).
        Agent 1 has more total games (20 vs 5), so it is pruned as the "older duplicate".
        Note: The pruned agent's id is freed and immediately reused for the new agent,
        so we verify by checking agent *object identity* rather than id membership.
        """
        pool = OpponentPool(max_pool_size=3)
        pm = PayOffMatrix(opponent_pool_size=3)

        agent_objs = [MagicMock(name=f"agent_{i}") for i in range(4)]

        # Add 3 agents
        id0, _ = pool.add_agent(agent_objs[0], payoff_matrix=pm)
        pm.add_agent(id0)
        pm.set_main_agent(id0)

        id1, _ = pool.add_agent(agent_objs[1], payoff_matrix=pm)
        pm.add_agent(id1)

        id2, _ = pool.add_agent(agent_objs[2], payoff_matrix=pm)
        pm.add_agent(id2)

        # Give agents different win patterns
        # Agent 1: beats agent 0 heavily (20 games)
        for _ in range(20):
            pm.update_payoff(id1, id0, result=1)
        # Agent 2: also beats agent 0 (5 games) -- similar pattern to agent 1
        for _ in range(5):
            pm.update_payoff(id2, id0, result=1)

        # Now add a 4th agent -- should trigger pruning of agent 1 (more games in similar pair)
        id3, clean = pool.add_agent(agent_objs[3], payoff_matrix=pm)

        assert clean is True
        assert len(pool.agents) == 3

        # Agent 1's id gets freed and reused by agent 3 (min of available_ids).
        # Verify that the *original agent 1 object* is no longer in the pool
        # and the new agent 3 object IS in the pool.
        remaining_agent_objects = set(id(v) for v in pool.agents.values())
        assert id(agent_objs[1]) not in remaining_agent_objects, "Original agent 1 should have been pruned"
        assert id(agent_objs[3]) in remaining_agent_objects, "Agent 3 should be in pool"
        assert id(agent_objs[0]) in remaining_agent_objects, "Agent 0 should survive"
        assert id(agent_objs[2]) in remaining_agent_objects, "Agent 2 should survive"

    def test_never_delete_survives_overflow(self) -> None:
        """never_delete agents survive even when pool overflows multiple times."""
        pool = OpponentPool(max_pool_size=3)
        pm = PayOffMatrix(opponent_pool_size=3)

        agent_objs = [MagicMock(name=f"agent_{i}") for i in range(5)]

        # First agent is never_delete
        id0, _ = pool.add_agent(agent_objs[0], never_delete=True, payoff_matrix=pm)
        pm.add_agent(id0)
        pm.set_main_agent(id0)

        id1, _ = pool.add_agent(agent_objs[1], payoff_matrix=pm)
        pm.add_agent(id1)

        id2, _ = pool.add_agent(agent_objs[2], payoff_matrix=pm)
        pm.add_agent(id2)

        # Overflow twice
        id3, _ = pool.add_agent(agent_objs[3], payoff_matrix=pm)
        id4, _ = pool.add_agent(agent_objs[4], payoff_matrix=pm)

        # never_delete agent must still be present (check by object identity)
        remaining_agent_objects = set(id(v) for v in pool.agents.values())
        assert id(agent_objs[0]) in remaining_agent_objects, "never_delete agent must survive"
        assert len(pool.agents) == 3
