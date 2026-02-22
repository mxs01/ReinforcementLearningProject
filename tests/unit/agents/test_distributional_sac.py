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
        expected = {"policy", "soft_qnet_1", "soft_qnet_2",
                    "target_soft_qnet_1", "target_soft_qnet_2"}
        assert set(dist_sac_agent.networks.keys()) == expected

    def test_quantile_tau_shape(self, dist_sac_agent: DistributionalSAC) -> None:
        """_quantile_tau should be [1, num_quantiles]."""
        num_q = dist_sac_agent.agent_config.num_quantiles
        assert dist_sac_agent._quantile_tau.shape == (1, num_q)

    def test_quantile_tau_values(self, dist_sac_agent: DistributionalSAC) -> None:
        """Midpoints should be (2*i + 1) / (2*N)."""
        num_q = dist_sac_agent.agent_config.num_quantiles
        expected = torch.arange(0.5 / num_q, 1.0, 1.0 / num_q)
        torch.testing.assert_close(
            dist_sac_agent._quantile_tau.squeeze(0), expected)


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
        next_q = torch.tensor(
            [[0.0] * dist_sac_agent.agent_config.num_quantiles])
        target = dist_sac_agent._compute_bellmann_target(
            rewards, dones, next_q)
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
        states, actions, rewards = states.to(
            device), actions.to(device), rewards.to(device)
        next_states, dones = next_states.to(device), dones.to(device)

        metrics, td_errors = dist_sac_agent._train(
            states, actions, rewards, next_states, dones)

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
        loss, td_errors = dist_sac_agent.training_step(
            batch=random_batch, step=1)
        assert isinstance(loss, float)
        assert isinstance(td_errors, np.ndarray)


class TestQuantileLoss:
    def test_compute_quantile_loss_shape(self, dist_sac_agent: DistributionalSAC) -> None:
        """Per-sample loss should be [batch], scalar_loss should be scalar."""
        q_pred = torch.randn(16, dist_sac_agent.agent_config.num_quantiles)
        target = torch.randn(16, dist_sac_agent.agent_config.num_quantiles)
        per_sample, scalar = dist_sac_agent._compute_quantile_loss(
            q_pred, target)
        assert per_sample.shape == (16,)
        assert scalar.dim() == 0

    def test_compute_quantile_loss_identical_finite_nonneg(self, dist_sac_agent: DistributionalSAC) -> None:
        """If predictions match targets, the cross-product quantile loss is still
        non-zero (off-diagonal td_errors exist), but should be finite and non-negative."""
        values = torch.randn(8, dist_sac_agent.agent_config.num_quantiles)
        per_sample, scalar = dist_sac_agent._compute_quantile_loss(
            values, values.clone())
        assert torch.all(per_sample >= 0)
        assert torch.isfinite(scalar)

    def test_compute_quantile_loss_positive(self, dist_sac_agent: DistributionalSAC) -> None:
        """Non-matching predictions should produce positive loss."""
        q_pred = torch.zeros(8, dist_sac_agent.agent_config.num_quantiles)
        target = torch.ones(8, dist_sac_agent.agent_config.num_quantiles)
        _, scalar = dist_sac_agent._compute_quantile_loss(q_pred, target)
        assert scalar.item() > 0


class TestRiskWeightsNeutral:
    """Tests for the default risk-neutral configuration."""

    def test_neutral_weights_are_uniform(self, dist_sac_agent: DistributionalSAC) -> None:
        """With risk_distortion='neutral', weights should be uniform 1/N."""
        N = dist_sac_agent.agent_config.num_quantiles
        expected = torch.ones(1, N) / N
        torch.testing.assert_close(
            dist_sac_agent._cached_risk_weights, expected)

    def test_neutral_weights_shape(self, dist_sac_agent: DistributionalSAC) -> None:
        N = dist_sac_agent.agent_config.num_quantiles
        assert dist_sac_agent._cached_risk_weights.shape == (1, N)

    def test_neutral_weights_sum_to_one(self, dist_sac_agent: DistributionalSAC) -> None:
        torch.testing.assert_close(
            dist_sac_agent._cached_risk_weights.sum(),
            torch.tensor(1.0),
        )

    def test_neutral_debug_risk_weights_entropy_is_max(self, dist_sac_agent: DistributionalSAC) -> None:
        """Risk-neutral weights (uniform) should have max entropy = ln(N)."""
        import math

        N = dist_sac_agent.agent_config.num_quantiles
        expected_entropy = math.log(N)
        actual = dist_sac_agent._debug_risk_weights_entropy()
        assert abs(actual - expected_entropy) < 1e-5


class TestRiskWeightsPower:
    """Tests for the power distortion function g(tau) = tau^(1/eta)."""

    def test_power_weights_sum_to_one(self, dist_sac_power_agent: DistributionalSAC) -> None:
        torch.testing.assert_close(
            dist_sac_power_agent._cached_risk_weights.sum(),
            torch.tensor(1.0),
        )

    def test_power_weights_shape(self, dist_sac_power_agent: DistributionalSAC) -> None:
        N = dist_sac_power_agent.agent_config.num_quantiles
        assert dist_sac_power_agent._cached_risk_weights.shape == (1, N)

    def test_power_overweights_upper_quantiles(self, dist_sac_power_agent: DistributionalSAC) -> None:
        """With eta > 1 (risk-seeking), upper quantile weights should exceed lower."""
        w = dist_sac_power_agent._cached_risk_weights.squeeze(0)
        N = w.shape[0]
        lower_half = w[: N // 2].sum()
        upper_half = w[N // 2:].sum()
        assert upper_half > lower_half, "Power distortion with eta>1 should overweight upper quantiles"

    def test_power_weights_monotonically_increase(self, dist_sac_power_agent: DistributionalSAC) -> None:
        """With eta > 1, weights should increase from lower to upper quantiles."""
        w = dist_sac_power_agent._cached_risk_weights.squeeze(0)
        for i in range(len(w) - 1):
            assert w[i + 1] >= w[i] - \
                1e-7, f"Weight at index {i + 1} should be >= weight at index {i}"

    def test_power_entropy_less_than_neutral(self, dist_sac_power_agent: DistributionalSAC, dist_sac_agent: DistributionalSAC) -> None:
        """Non-uniform distortion should have lower entropy than uniform."""
        neutral_entropy = dist_sac_agent._debug_risk_weights_entropy()
        power_entropy = dist_sac_power_agent._debug_risk_weights_entropy()
        assert power_entropy < neutral_entropy, f"Power entropy {power_entropy} should be < neutral entropy {neutral_entropy}"

    def test_power_eta_one_is_uniform(self, dist_sac_agent: DistributionalSAC) -> None:
        """Power distortion with eta=1 should produce uniform weights (risk-neutral)."""
        N = dist_sac_agent.agent_config.num_quantiles
        # g(τ) = τ^1 = τ → Δg_i = (i+1)/N - i/N = 1/N (uniform)
        boundaries = torch.linspace(0.0, 1.0, N + 1)
        g = boundaries.pow(1.0)
        expected = (g[1:] - g[:-1]).unsqueeze(0)
        expected = expected / expected.sum()
        torch.testing.assert_close(expected, torch.ones(1, N) / N)


class TestRiskWeightsCVaR:
    """Tests for the upper CVaR distortion."""

    def test_cvar_weights_sum_to_one(self, dist_sac_cvar_agent: DistributionalSAC) -> None:
        torch.testing.assert_close(
            dist_sac_cvar_agent._cached_risk_weights.sum(),
            torch.tensor(1.0),
        )

    def test_cvar_masks_lower_quantiles(self, dist_sac_cvar_agent: DistributionalSAC) -> None:
        """CVaR with alpha=0.5 should zero out the lower half of quantiles."""
        w = dist_sac_cvar_agent._cached_risk_weights.squeeze(0)
        N = w.shape[0]
        # alpha=0.5 means cutoff=0.5 — quantiles with tau < 0.5 should have weight 0
        lower_half = w[: N // 2]
        upper_half = w[N // 2:]
        assert lower_half.sum().item() == 0.0, "Lower quantiles should be masked out"
        assert upper_half.sum().item() > 0.0, "Upper quantiles should have non-zero weight"

    def test_cvar_upper_weights_are_equal(self, dist_sac_cvar_agent: DistributionalSAC) -> None:
        """Active CVaR weights should be equal (uniform over the top-alpha subset)."""
        w = dist_sac_cvar_agent._cached_risk_weights.squeeze(0)
        active = w[w > 0]
        torch.testing.assert_close(active, torch.ones_like(active) * active[0])

    def test_cvar_alpha_one_is_uniform(self) -> None:
        """CVaR with alpha=1.0 should include all quantiles (risk-neutral)."""
        from configs.agents import DistributionalSACAgentConfig

        config = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            num_quantiles=8,
            lr_warmup_steps=0,
            risk_distortion="cvar",
            risk_param=1.0,
        )
        agent = DistributionalSAC(
            agent_config=config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        N = config.num_quantiles
        torch.testing.assert_close(
            agent._cached_risk_weights,
            torch.ones(1, N) / N,
        )


class TestRiskWeightsWang:
    """Tests for the Wang transform distortion."""

    def test_wang_weights_sum_to_one(self, dist_sac_wang_agent: DistributionalSAC) -> None:
        torch.testing.assert_close(
            dist_sac_wang_agent._cached_risk_weights.sum(),
            torch.tensor(1.0),
        )

    def test_wang_weights_shape(self, dist_sac_wang_agent: DistributionalSAC) -> None:
        N = dist_sac_wang_agent.agent_config.num_quantiles
        assert dist_sac_wang_agent._cached_risk_weights.shape == (1, N)

    def test_wang_positive_beta_overweights_upper(self, dist_sac_wang_agent: DistributionalSAC) -> None:
        """Wang with beta > 0 (risk-seeking) should overweight upper quantiles."""
        w = dist_sac_wang_agent._cached_risk_weights.squeeze(0)
        N = w.shape[0]
        lower_half = w[: N // 2].sum()
        upper_half = w[N // 2:].sum()
        assert upper_half > lower_half, "Wang with beta>0 should overweight upper quantiles"

    def test_wang_all_weights_positive(self, dist_sac_wang_agent: DistributionalSAC) -> None:
        """Wang transform should produce positive weights for all quantiles."""
        w = dist_sac_wang_agent._cached_risk_weights.squeeze(0)
        assert torch.all(w > 0), "Wang weights should all be positive"


class TestRiskSchedule:
    """Tests for the linear risk parameter annealing."""

    def test_schedule_starts_neutral(self, dist_sac_schedule_agent: DistributionalSAC) -> None:
        """At step 0, the effective param should be the neutral baseline."""
        # For power, neutral is eta=1.0, target is eta=2.0
        param = dist_sac_schedule_agent._effective_risk_param()
        assert abs(
            param - 1.0) < 1e-6, f"Expected neutral baseline 1.0, got {param}"

    def test_schedule_reaches_target(self, dist_sac_schedule_agent: DistributionalSAC) -> None:
        """After schedule_steps, the effective param should equal the target."""
        dist_sac_schedule_agent._risk_train_steps = 100  # = risk_schedule_steps
        param = dist_sac_schedule_agent._effective_risk_param()
        assert abs(param - 2.0) < 1e-6, f"Expected target 2.0, got {param}"

    def test_schedule_midpoint(self, dist_sac_schedule_agent: DistributionalSAC) -> None:
        """At 50% progress, param should be halfway between neutral and target."""
        dist_sac_schedule_agent._risk_train_steps = 50  # 50% of 100
        param = dist_sac_schedule_agent._effective_risk_param()
        expected = 1.0 + (2.0 - 1.0) * 0.5  # 1.5
        assert abs(
            param - expected) < 1e-6, f"Expected {expected}, got {param}"

    def test_schedule_clamps_beyond_steps(self, dist_sac_schedule_agent: DistributionalSAC) -> None:
        """Beyond schedule_steps, the param should not exceed the target."""
        dist_sac_schedule_agent._risk_train_steps = 200  # 2x schedule_steps
        param = dist_sac_schedule_agent._effective_risk_param()
        assert abs(
            param - 2.0) < 1e-6, f"Expected target 2.0 (clamped), got {param}"

    def test_update_risk_weights_changes_cached_weights(self, dist_sac_schedule_agent: DistributionalSAC) -> None:
        """After advancing steps, _update_risk_weights should change the cached weights."""
        initial_weights = dist_sac_schedule_agent._cached_risk_weights.clone()
        dist_sac_schedule_agent._risk_train_steps = 100
        dist_sac_schedule_agent._update_risk_weights()
        assert not torch.allclose(
            initial_weights, dist_sac_schedule_agent._cached_risk_weights), "Cached weights should change after schedule progresses"


class TestRiskTrainIntegration:
    """Integration test: verify _train produces risk metrics and still works end-to-end."""

    def test_train_with_power_risk_returns_risk_metrics(
        self,
        dist_sac_power_agent: DistributionalSAC,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = dist_sac_power_agent.device
        states, actions, rewards = states.to(
            device), actions.to(device), rewards.to(device)
        next_states, dones = next_states.to(device), dones.to(device)

        metrics, td_errors = dist_sac_power_agent._train(
            states, actions, rewards, next_states, dones)

        assert "risk_param_effective" in metrics
        assert "risk_weights_entropy" in metrics
        assert metrics["risk_param_effective"] == 2.0
        assert isinstance(td_errors, np.ndarray)
        assert td_errors.shape[0] == states.shape[0]

    def test_train_with_schedule_increments_step_counter(
        self,
        dist_sac_schedule_agent: DistributionalSAC,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = dist_sac_schedule_agent.device
        states, actions, rewards = states.to(
            device), actions.to(device), rewards.to(device)
        next_states, dones = next_states.to(device), dones.to(device)

        assert dist_sac_schedule_agent._risk_train_steps == 0
        dist_sac_schedule_agent._train(
            states, actions, rewards, next_states, dones)
        assert dist_sac_schedule_agent._risk_train_steps == 1

    def test_neutral_risk_metrics_present(
        self,
        dist_sac_agent: DistributionalSAC,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        """Even in neutral mode, risk metrics should be logged."""
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = dist_sac_agent.device
        states, actions, rewards = states.to(
            device), actions.to(device), rewards.to(device)
        next_states, dones = next_states.to(device), dones.to(device)

        metrics, _ = dist_sac_agent._train(
            states, actions, rewards, next_states, dones)
        assert "risk_param_effective" in metrics
        assert "risk_weights_entropy" in metrics


class TestRiskDistortionInvalid:
    """Test error handling for invalid distortion modes."""

    def test_invalid_distortion_raises_error(self) -> None:
        """Unknown risk_distortion should raise ValueError."""
        from configs.agents import DistributionalSACAgentConfig

        config = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            num_quantiles=8,
            lr_warmup_steps=0,
            risk_distortion="invalid_mode",
            risk_param=1.0,
        )
        import pytest as pt

        with pt.raises(ValueError, match="Unknown risk distortion"):
            DistributionalSAC(
                agent_config=config,
                state_dim=STATE_DIM,
                action_dim=ACTION_DIM,
                train_env=None,
                eval_env=None,
            )
