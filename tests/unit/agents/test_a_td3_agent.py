"""
Tests for the A-TD3 (Asynchronous TD3) agent.
"""

import math

import numpy as np
import pytest
import torch
from pytest_mock import MockerFixture

from agents.A_TD3 import ATD3Agent, _truncate_weights
from configs.agents import A_TD3AgentConfig

STATE_DIM = (18,)
ACTION_DIM = (4,)


class TestTruncateWeights:
    """Unit tests for the _truncate_weights helper function."""

    def test_ratio_less_than_one(self) -> None:
        result = _truncate_weights(0.3, 0.5, 1.5)
        assert result == 0.5  # max(0.5, 0.3) = 0.5

    def test_ratio_less_than_one_above_param1(self) -> None:
        result = _truncate_weights(0.7, 0.5, 1.5)
        assert result == 0.7  # max(0.5, 0.7) = 0.7

    def test_ratio_greater_than_one(self) -> None:
        result = _truncate_weights(2.0, 0.5, 1.5)
        expected = min(2.0 / (1.0 + math.exp(-2.0 / 2.0)), 1.5)
        assert result == pytest.approx(expected)

    def test_ratio_non_finite(self) -> None:
        assert _truncate_weights(float("inf"), 0.5, 1.5) == 1.0
        assert _truncate_weights(float("nan"), 0.5, 1.5) == 1.0

    def test_ratio_zero(self) -> None:
        assert _truncate_weights(0.0, 0.5, 1.5) == 1.0

    def test_ratio_negative(self) -> None:
        assert _truncate_weights(-1.0, 0.5, 1.5) == 1.0


class TestATD3Init:
    def test_init_without_global_network(self, a_td3_agent: ATD3Agent) -> None:
        assert a_td3_agent.global_network is None
        assert a_td3_agent.logging_enabled is False

    def test_adaptive_weights_enabled(self, a_td3_agent: ATD3Agent) -> None:
        """Our test config has adaptive_weights_actor=True, adaptive_weights_critic=True."""
        assert a_td3_agent._adaptive_weights_actor is True
        assert a_td3_agent._adaptive_weights_critic is True
        assert a_td3_agent._reward_actor == 0.0
        assert a_td3_agent._reward_actor_idx == 0


class TestATD3WithGlobalNetwork:
    def test_push_to_global_does_local_step_when_no_global(
        self,
        a_td3_agent: ATD3Agent,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        """Without global network, _push_to_global should do a local optimizer step."""
        # Run a forward pass to generate gradients
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = a_td3_agent.device
        states = states.to(device)

        # Manually compute a loss to generate gradients
        pred = a_td3_agent.networks["policy"](states)
        loss = pred.mean()
        a_td3_agent.optimizers["policy"].zero_grad()
        loss.backward()

        old_params = [p.clone() for p in a_td3_agent.networks["policy"].parameters()]
        a_td3_agent._push_to_global("policy")

        # Parameters should have changed
        any_changed = False
        for old, new in zip(old_params, a_td3_agent.networks["policy"].parameters()):
            if not torch.allclose(old, new, atol=1e-10):
                any_changed = True
                break
        assert any_changed

    def test_push_to_global_with_global_network(self, a_td3_config: A_TD3AgentConfig) -> None:
        """With global network, _push_to_global should update global params."""

        global_net = ATD3Agent(
            agent_config=a_td3_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
            global_network=None,
        )
        worker = ATD3Agent(
            agent_config=a_td3_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
            global_network=global_net,
        )
        # Generate gradients on the worker
        states = torch.randn(4, STATE_DIM[0])
        pred = worker.networks["policy"](states)
        loss = pred.mean()
        worker.optimizers["policy"].zero_grad()
        loss.backward()

        old_global_params = [p.clone() for p in global_net.networks["policy"].parameters()]
        worker._push_to_global("policy")

        # Global parameters should have been updated
        any_changed = False
        for old, new in zip(old_global_params, global_net.networks["policy"].parameters()):
            if not torch.allclose(old, new, atol=1e-10):
                any_changed = True
                break
        assert any_changed


class TestATD3Train:
    def test_train_returns_metrics(
        self,
        a_td3_agent: ATD3Agent,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = a_td3_agent.device
        states, actions, rewards = states.to(device), actions.to(device), rewards.to(device)
        next_states, dones = next_states.to(device), dones.to(device)

        metrics, td_errors = a_td3_agent._train(states, actions, rewards, next_states, dones)
        assert "loss" in metrics
        assert "loss_q1" in metrics
        assert "loss_q2" in metrics
        assert isinstance(td_errors, np.ndarray)

    def test_training_step_overrides_base(
        self,
        a_td3_agent: ATD3Agent,
        random_batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        mocker: MockerFixture,
    ) -> None:
        """ATD3Agent.training_step overrides the base. Test that it works without wandb
        when logging_enabled=False (the default for tests)."""
        # wandb.log should NOT be called when logging_enabled=False
        mock_log = mocker.patch("wandb.log")
        loss, td_errors = a_td3_agent.training_step(batch=random_batch, step=1)
        assert isinstance(loss, float)
        mock_log.assert_not_called()

    def test_training_step_logs_when_enabled(
        self,
        a_td3_config: A_TD3AgentConfig,
        random_batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        mocker: MockerFixture,
    ) -> None:
        mock_log = mocker.patch("wandb.log")
        agent = ATD3Agent(
            agent_config=a_td3_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
            global_network=None,
            logging_enabled=True,
        )
        loss, _ = agent.training_step(batch=random_batch, step=1)
        mock_log.assert_called_once()


class TestATD3AdaptiveWeights:
    def test_compute_adaptive_actor_weight_initial(self, a_td3_agent: ATD3Agent) -> None:
        """First call with idx=0 should return 1.0."""
        w = a_td3_agent._compute_adaptive_actor_weight(1.0)
        assert w == 1.0

    def test_update_and_compute_actor_weight(self, a_td3_agent: ATD3Agent) -> None:
        a_td3_agent._update_reward_actor(5.0)
        a_td3_agent._update_reward_actor(5.0)
        w = a_td3_agent._compute_adaptive_actor_weight(5.0)
        # With constant rewards, ratio should be ~1.0, so weight ~1.0
        assert 0.5 <= w <= 1.5

    def test_compute_adaptive_critics_weight_initial(self, a_td3_agent: ATD3Agent) -> None:
        w1, w2 = a_td3_agent._compute_adaptive_critics_weight(1.0, 1.0)
        assert w1 == 1.0
        assert w2 == 1.0
