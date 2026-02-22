"""
Tests for the TD3 (Twin Delayed DDPG) agent.
"""

import numpy as np
import torch
from pytest_mock import MockerFixture

from agents.TD3 import TD3Agent

STATE_DIM = (18,)
ACTION_DIM = (4,)


class TestTD3AgentInit:
    """TD3-specific initialization tests."""

    def test_count_starts_at_zero(self, td3_agent: TD3Agent) -> None:
        assert td3_agent.count == 0

    def test_networks_registered(self, td3_agent: TD3Agent) -> None:
        expected = {"policy", "target_policy", "critic_1", "critic_2", "target_critic_1", "target_critic_2"}
        assert set(td3_agent.networks.keys()) == expected

    def test_target_networks_synced(self, td3_agent: TD3Agent) -> None:
        """Target networks should be synced with online networks at init."""
        for target, online in [("target_policy", "policy"), ("target_critic_1", "critic_1"), ("target_critic_2", "critic_2")]:
            for tp, op in zip(td3_agent.networks[target].parameters(), td3_agent.networks[online].parameters()):
                assert torch.allclose(tp, op), f"{target} != {online}"


class TestTD3ActionSelection:
    def test_train_action_has_noise(self, td3_agent: TD3Agent) -> None:
        """In training, actions should include exploration noise."""
        state = np.random.randn(*STATE_DIM).astype(np.float32)
        td3_agent._set_model_to_train()

        # Collect multiple actions; with noise they should vary
        actions = []
        for _ in range(10):
            action, log_prob = td3_agent.select_action(state)
            assert log_prob is None  # TD3 is deterministic, returns None for log_prob
            actions.append(action)

        actions = np.array(actions)
        # Check that actions are not all identical (noise should vary them)
        assert not np.allclose(actions[0], actions[-1], atol=1e-6), "Training actions should vary due to exploration noise"

    def test_train_action_clamped(self, td3_agent: TD3Agent) -> None:
        state = np.random.randn(*STATE_DIM).astype(np.float32)
        td3_agent._set_model_to_train()
        action, _ = td3_agent.select_action(state)
        assert np.all(action >= -1.0 - 1e-6) and np.all(action <= 1.0 + 1e-6)

    def test_eval_action_deterministic(self, td3_agent: TD3Agent) -> None:
        state = np.random.randn(*STATE_DIM).astype(np.float32)
        td3_agent._set_model_to_eval()
        a1 = td3_agent.select_action(state)
        a2 = td3_agent.select_action(state)
        np.testing.assert_array_almost_equal(a1, a2)


class TestTD3Train:
    def test_train_returns_metrics(
        self,
        td3_agent: TD3Agent,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = td3_agent.device
        states, actions, rewards = states.to(device), actions.to(device), rewards.to(device)
        next_states, dones = next_states.to(device), dones.to(device)

        metrics, td_errors = td3_agent._train(states, actions, rewards, next_states, dones)

        assert "loss" in metrics
        assert "loss_q1" in metrics
        assert "loss_q2" in metrics
        assert isinstance(td_errors, np.ndarray)

    def test_delayed_policy_update(
        self,
        td3_agent: TD3Agent,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        """Policy should only update every `policy_update_freq` steps."""
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = td3_agent.device
        states, actions, rewards = states.to(device), actions.to(device), rewards.to(device)
        next_states, dones = next_states.to(device), dones.to(device)

        # First step: count=1, policy_update_freq=2 => no policy update
        metrics1, _ = td3_agent._train(states, actions, rewards, next_states, dones)
        assert "loss_policy" not in metrics1, "Policy should not update on step 1"

        # Second step: count=2 => policy update
        metrics2, _ = td3_agent._train(states, actions, rewards, next_states, dones)
        assert "loss_policy" in metrics2, "Policy should update on step 2"

    def test_training_step_with_wandb_mock(
        self,
        td3_agent: TD3Agent,
        random_batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        mocker: MockerFixture,
    ) -> None:
        mocker.patch("wandb.log")
        loss, td_errors = td3_agent.training_step(batch=random_batch, step=1)
        assert isinstance(loss, float)
        assert isinstance(td_errors, np.ndarray)


class TestTD3NetworkForwardPass:
    def test_actor_forward(self, td3_agent: TD3Agent) -> None:
        state = torch.randn(8, STATE_DIM[0])
        action = td3_agent.networks["policy"](state)
        assert action.shape == (8, ACTION_DIM[0])
        # Tanh output should be in [-1, 1]
        assert torch.all(action >= -1.0) and torch.all(action <= 1.0)

    def test_critic_forward(self, td3_agent: TD3Agent) -> None:
        state = torch.randn(8, STATE_DIM[0])
        action = torch.randn(8, ACTION_DIM[0])
        q = td3_agent.networks["critic_1"](state, action)
        assert q.shape == (8, 1)
