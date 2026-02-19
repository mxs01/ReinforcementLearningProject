"""
Tests for the Distributional SAC agent (quantile critics).
"""

import numpy as np
import torch
from pytest_mock import MockerFixture

from agents.distributional_SAC import DistributionalSAC

STATE_DIM = (18,)
ACTION_DIM = (4,)


class TestDistributionalSACInit:
    def test_quantile_critics_registered(self, dist_sac_agent: DistributionalSAC) -> None:
        expected = {"policy", "soft_qnet_1", "soft_qnet_2", "target_soft_qnet_1", "target_soft_qnet_2"}
        assert set(dist_sac_agent.networks.keys()) == expected

    def test_quantile_tau_shape(self, dist_sac_agent: DistributionalSAC) -> None:
        """_quantile_tau should be [1, num_quantiles]."""
        num_q = dist_sac_agent.agent_config.num_quantiles
        assert dist_sac_agent._quantile_tau.shape == (1, num_q)

    def test_quantile_tau_values(self, dist_sac_agent: DistributionalSAC) -> None:
        """Midpoints should be (2*i + 1) / (2*N)."""
        num_q = dist_sac_agent.agent_config.num_quantiles
        expected = torch.arange(0.5 / num_q, 1.0, 1.0 / num_q)
        torch.testing.assert_close(dist_sac_agent._quantile_tau.squeeze(0), expected)


class TestDistributionalSACForwardPass:
    def test_quantile_critic_output_shape(self, dist_sac_agent: DistributionalSAC) -> None:
        """Quantile critics should output [batch, num_quantiles]."""
        num_q = dist_sac_agent.agent_config.num_quantiles
        state = torch.randn(8, STATE_DIM[0])
        action = torch.randn(8, ACTION_DIM[0])
        q = dist_sac_agent.networks["soft_qnet_1"](state, action)
        assert q.shape == (8, num_q)

    def test_actor_network_reuses_sac_actor(self, dist_sac_agent: DistributionalSAC) -> None:
        """Policy network should be the same ActorNetwork from SAC."""
        state = torch.randn(4, STATE_DIM[0])
        mu, log_std = dist_sac_agent.networks["policy"](state)
        assert mu.shape == (4, ACTION_DIM[0])
        assert log_std.shape == (4, ACTION_DIM[0])


class TestDistributionalSACBellman:
    def test_bellman_target_no_clipping(self, dist_sac_agent: DistributionalSAC) -> None:
        """Distributional SAC should NOT clamp per-quantile Bellman targets."""
        rewards = torch.tensor([[200.0]])
        dones = torch.zeros(1, 1)
        next_q = torch.tensor([[0.0] * dist_sac_agent.agent_config.num_quantiles])
        target = dist_sac_agent._compute_bellmann_target(rewards, dones, next_q)
        # All quantile targets should be 200.0 (no clamping)
        assert torch.all(target == 200.0)


class TestDistributionalSACTrain:
    def test_train_returns_metrics_and_td_errors(
        self,
        dist_sac_agent: DistributionalSAC,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = dist_sac_agent.device
        states, actions, rewards = states.to(device), actions.to(device), rewards.to(device)
        next_states, dones = next_states.to(device), dones.to(device)

        metrics, td_errors = dist_sac_agent._train(states, actions, rewards, next_states, dones)

        assert "loss" in metrics
        assert "loss_q1" in metrics
        assert "loss_q2" in metrics
        assert "loss_policy" in metrics
        assert isinstance(td_errors, np.ndarray)
        assert td_errors.shape[0] == states.shape[0]

    def test_training_step_wrapper(
        self,
        dist_sac_agent: DistributionalSAC,
        random_batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        mocker: MockerFixture,
    ) -> None:
        mocker.patch("wandb.log")
        loss, td_errors = dist_sac_agent.training_step(batch=random_batch, step=1)
        assert isinstance(loss, float)
        assert isinstance(td_errors, np.ndarray)


class TestQuantileLoss:
    def test_compute_quantile_loss_shape(self, dist_sac_agent: DistributionalSAC) -> None:
        """Per-sample loss should be [batch], scalar_loss should be scalar."""
        q_pred = torch.randn(16, dist_sac_agent.agent_config.num_quantiles)
        target = torch.randn(16, dist_sac_agent.agent_config.num_quantiles)
        per_sample, scalar = dist_sac_agent._compute_quantile_loss(q_pred, target)
        assert per_sample.shape == (16,)
        assert scalar.dim() == 0

    def test_compute_quantile_loss_identical_finite_nonneg(self, dist_sac_agent: DistributionalSAC) -> None:
        """If predictions match targets, the cross-product quantile loss is still
        non-zero (off-diagonal td_errors exist), but should be finite and non-negative."""
        values = torch.randn(8, dist_sac_agent.agent_config.num_quantiles)
        per_sample, scalar = dist_sac_agent._compute_quantile_loss(values, values.clone())
        assert torch.all(per_sample >= 0)
        assert torch.isfinite(scalar)

    def test_compute_quantile_loss_positive(self, dist_sac_agent: DistributionalSAC) -> None:
        """Non-matching predictions should produce positive loss."""
        q_pred = torch.zeros(8, dist_sac_agent.agent_config.num_quantiles)
        target = torch.ones(8, dist_sac_agent.agent_config.num_quantiles)
        _, scalar = dist_sac_agent._compute_quantile_loss(q_pred, target)
        assert scalar.item() > 0
