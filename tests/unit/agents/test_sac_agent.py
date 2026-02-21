"""
Tests for the SAC (Soft Actor-Critic) agent.
"""

import numpy as np
import pytest
import torch

from agents.SAC import SACAgent
from configs.agents import SACAgentConfig

STATE_DIM = (18,)
ACTION_DIM = (4,)


class TestSACAgentInit:
    """SAC-specific initialization tests."""

    def test_auto_alpha_creates_log_alpha(self, sac_config_auto_alpha: SACAgentConfig) -> None:
        agent = SACAgent(
            agent_config=sac_config_auto_alpha,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        assert agent.log_alpha is not None
        assert agent.log_alpha.requires_grad
        assert agent.alpha_optimizer is not None

    def test_fixed_alpha_no_log_alpha(self, sac_config_fixed_alpha: SACAgentConfig) -> None:
        agent = SACAgent(
            agent_config=sac_config_fixed_alpha,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        assert agent.log_alpha is None
        assert agent.alpha_optimizer is None

    def test_target_entropy_default(self, sac_agent: SACAgent) -> None:
        """Default target entropy should be -0.5 * action_dim."""
        expected = -0.5 * float(ACTION_DIM[0])
        assert torch.isclose(sac_agent.target_entropy, torch.tensor(expected))

    def test_target_entropy_custom(self) -> None:
        cfg = SACAgentConfig(
            agent_mode="SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            target_entropy=-3.0,
            lr_warmup_steps=0,
        )
        agent = SACAgent(
            agent_config=cfg,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        assert agent.target_entropy.item() == -3.0


class TestSACActionSelection:
    """Test action selection in train and eval modes."""

    def test_select_action_train_returns_action_and_log_prob(self, sac_agent: SACAgent) -> None:
        state = np.random.randn(*STATE_DIM).astype(np.float32)
        sac_agent._set_model_to_train()
        action, log_prob = sac_agent.select_action(state)
        assert action.shape == ACTION_DIM
        assert log_prob is not None

    def test_select_action_train_bounded(self, sac_agent: SACAgent) -> None:
        """Actions from tanh squashing should be in [-1, 1]."""
        state = np.random.randn(*STATE_DIM).astype(np.float32)
        sac_agent._set_model_to_train()
        action, _ = sac_agent.select_action(state)
        assert np.all(action >= -1.0 - 1e-6) and np.all(action <= 1.0 + 1e-6)

    def test_select_action_eval_deterministic(self, sac_agent: SACAgent) -> None:
        state = np.random.randn(*STATE_DIM).astype(np.float32)
        sac_agent._set_model_to_eval()
        action = sac_agent.select_action(state)
        assert action.shape == ACTION_DIM

    def test_select_action_eval_is_deterministic_same_state(self, sac_agent: SACAgent) -> None:
        """Eval actions should be deterministic: same state -> same action."""
        state = np.random.randn(*STATE_DIM).astype(np.float32)
        sac_agent._set_model_to_eval()
        a1 = sac_agent.select_action(state)
        a2 = sac_agent.select_action(state)
        np.testing.assert_array_almost_equal(a1, a2)


class TestSACTrain:
    """Test the internal _train method."""

    def test_train_returns_metrics_and_td_errors(
        self,
        sac_agent: SACAgent,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        states, actions, rewards, next_states, dones = random_batch_tensors
        states = states.to(sac_agent.device)
        actions = actions.to(sac_agent.device)
        rewards = rewards.to(sac_agent.device)
        next_states = next_states.to(sac_agent.device)
        dones = dones.to(sac_agent.device)

        metrics, td_errors = sac_agent._train(states, actions, rewards, next_states, dones)

        assert "loss" in metrics
        assert "loss_q1" in metrics
        assert "loss_q2" in metrics
        assert "loss_policy" in metrics
        assert "alpha" in metrics
        assert isinstance(td_errors, np.ndarray)
        assert td_errors.shape[0] == states.shape[0]

    def test_train_with_weights(
        self,
        sac_agent: SACAgent,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = sac_agent.device
        states, actions, rewards = states.to(device), actions.to(device), rewards.to(device)
        next_states, dones = next_states.to(device), dones.to(device)
        weights = torch.ones(states.shape[0], 1, device=device)

        metrics, td_errors = sac_agent._train(states, actions, rewards, next_states, dones, weights=weights)
        assert "loss" in metrics

    def test_train_modifies_parameters(
        self,
        sac_agent: SACAgent,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        """After a training step, at least some parameters should have changed."""
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = sac_agent.device
        states, actions, rewards = states.to(device), actions.to(device), rewards.to(device)
        next_states, dones = next_states.to(device), dones.to(device)

        # Save original parameters
        original_params = {n: p.clone() for n, p in sac_agent.networks.named_parameters()}

        sac_agent._train(states, actions, rewards, next_states, dones)

        # At least one parameter should have changed
        any_changed = False
        for n, p in sac_agent.networks.named_parameters():
            if not torch.allclose(original_params[n], p, atol=1e-10):
                any_changed = True
                break
        assert any_changed, "No parameters changed after training step"


class TestSACAlpha:
    """Test entropy temperature handling."""

    def test_current_alpha_auto(self, sac_config_auto_alpha: SACAgentConfig) -> None:
        agent = SACAgent(
            agent_config=sac_config_auto_alpha,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        alpha = agent._current_alpha()
        assert alpha.item() > 0

    def test_current_alpha_fixed(self, sac_config_fixed_alpha: SACAgentConfig) -> None:
        agent = SACAgent(
            agent_config=sac_config_fixed_alpha,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        alpha = agent._current_alpha()
        assert alpha.item() == pytest.approx(0.2, abs=1e-6)

    def test_alpha_update_changes_alpha(self, sac_config_auto_alpha: SACAgentConfig) -> None:
        agent = SACAgent(
            agent_config=sac_config_auto_alpha,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        initial_alpha = agent._current_alpha().item()
        log_probs = torch.randn(32, 1)
        agent._update_alpha(log_probs)
        new_alpha = agent._current_alpha().item()
        # Alpha should have changed after update
        assert initial_alpha != pytest.approx(new_alpha, abs=1e-10)

    def test_get_entropy_diagnostics(self, sac_agent: SACAgent) -> None:
        diag = sac_agent.get_entropy_diagnostics()
        assert "alpha" in diag
        assert "target_entropy" in diag


class TestSACNetworkForwardPass:
    """Test forward passes of SAC sub-networks."""

    def test_actor_forward_returns_mu_log_std(self, sac_agent: SACAgent) -> None:
        state = torch.randn(8, STATE_DIM[0])
        mu, log_std = sac_agent.networks["policy"](state)
        assert mu.shape == (8, ACTION_DIM[0])
        assert log_std.shape == (8, ACTION_DIM[0])

    def test_critic_forward_returns_scalar(self, sac_agent: SACAgent) -> None:
        state = torch.randn(8, STATE_DIM[0])
        action = torch.randn(8, ACTION_DIM[0])
        q = sac_agent.networks["soft_qnet_1"](state, action)
        assert q.shape == (8, 1)
