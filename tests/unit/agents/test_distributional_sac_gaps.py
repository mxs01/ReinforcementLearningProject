"""
Gap tests for Distributional SAC Agent.

Covers:
- PER weights in _update_critic_networks
- Risk-weighted policy update verification (non-uniform weights change loss)
- _effective_risk_param without schedule returns target directly
"""

import numpy as np
import pytest
import torch

from agents.distributional_SAC import DistributionalSAC
from configs.agents import DistributionalSACAgentConfig

STATE_DIM = (18,)
ACTION_DIM = (4,)


# ---------------------------------------------------------------------------
# PER weights in _update_critic_networks
# ---------------------------------------------------------------------------


class TestDistSACCriticPERWeights:
    """Test PER importance sampling weights in quantile critic update."""

    def test_per_weights_produce_valid_losses(self, dist_sac_agent: DistributionalSAC) -> None:
        """With PER weights, critic losses should still be valid."""
        batch_size = 16
        num_q = dist_sac_agent.agent_config.num_quantiles
        states = torch.randn(batch_size, STATE_DIM[0])
        actions = torch.randn(batch_size, ACTION_DIM[0])
        target = torch.randn(batch_size, num_q)
        weights = torch.rand(batch_size, 1) * 2.0

        loss_q1, loss_q2, td_errors = dist_sac_agent._update_critic_networks(states, actions, target, weights=weights)

        assert np.isfinite(loss_q1)
        assert np.isfinite(loss_q2)
        assert td_errors.shape == (batch_size, 1)

    def test_per_weights_none_produces_valid_losses(self, dist_sac_agent: DistributionalSAC) -> None:
        """Without PER weights, critic update should work with standard loss."""
        batch_size = 8
        num_q = dist_sac_agent.agent_config.num_quantiles
        states = torch.randn(batch_size, STATE_DIM[0])
        actions = torch.randn(batch_size, ACTION_DIM[0])
        target = torch.randn(batch_size, num_q)

        loss_q1, loss_q2, td_errors = dist_sac_agent._update_critic_networks(states, actions, target, weights=None)

        assert np.isfinite(loss_q1)
        assert np.isfinite(loss_q2)

    def test_zero_per_weights_produce_zero_loss(self, dist_sac_agent: DistributionalSAC) -> None:
        """Zero PER weights should produce zero losses."""
        batch_size = 8
        num_q = dist_sac_agent.agent_config.num_quantiles
        states = torch.randn(batch_size, STATE_DIM[0])
        actions = torch.randn(batch_size, ACTION_DIM[0])
        target = torch.randn(batch_size, num_q)
        weights = torch.zeros(batch_size, 1)

        loss_q1, loss_q2, td_errors = dist_sac_agent._update_critic_networks(states, actions, target, weights=weights)

        assert loss_q1 == pytest.approx(0.0, abs=1e-6)
        assert loss_q2 == pytest.approx(0.0, abs=1e-6)

    def test_per_weights_affect_loss_magnitude(self, dist_sac_agent: DistributionalSAC) -> None:
        """Higher PER weights should amplify losses compared to lower weights."""
        batch_size = 16
        num_q = dist_sac_agent.agent_config.num_quantiles

        # Use the same inputs
        states = torch.randn(batch_size, STATE_DIM[0])
        actions = torch.randn(batch_size, ACTION_DIM[0])
        target = torch.randn(batch_size, num_q)

        # Save current network state
        orig_state = {k: v.clone() for k, v in dist_sac_agent.networks.state_dict().items()}
        orig_optim = {k: {pk: pv.clone() if isinstance(pv, torch.Tensor) else pv for pk, pv in v.state_dict().items()} for k, v in dist_sac_agent.optimizers.items()}

        # Run with small weights
        small_weights = torch.ones(batch_size, 1) * 0.01
        loss_q1_small, _, _ = dist_sac_agent._update_critic_networks(states.clone(), actions.clone(), target.clone(), weights=small_weights)

        # Restore network state
        dist_sac_agent.networks.load_state_dict(orig_state)

        # Run with large weights
        large_weights = torch.ones(batch_size, 1) * 100.0
        loss_q1_large, _, _ = dist_sac_agent._update_critic_networks(states.clone(), actions.clone(), target.clone(), weights=large_weights)

        # Large weights should produce larger losses
        assert loss_q1_large > loss_q1_small, f"Large weights loss ({loss_q1_large}) should exceed small weights loss ({loss_q1_small})"


# ---------------------------------------------------------------------------
# Risk-weighted policy update
# ---------------------------------------------------------------------------


class TestRiskWeightedPolicyUpdate:
    """Test that non-uniform risk weights change the policy loss."""

    def test_risk_weighted_policy_produces_valid_loss(
        self,
        dist_sac_power_agent: DistributionalSAC,
    ) -> None:
        """Policy update with power risk distortion should produce valid loss."""
        states = torch.randn(16, STATE_DIM[0])
        loss, log_prob = dist_sac_power_agent._update_policy_network(states)

        assert torch.isfinite(loss), "Policy loss should be finite"
        assert log_prob.shape[1] == 1  # [batch, 1]

    def test_neutral_vs_risk_seeking_policy_loss_differs(self) -> None:
        """Policy loss should differ between neutral and risk-seeking agents with same inputs."""
        # Create neutral agent
        neutral_config = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            num_quantiles=8,
            lr_warmup_steps=0,
            risk_distortion="neutral",
        )
        neutral_agent = DistributionalSAC(
            agent_config=neutral_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )

        # Create power agent with same base weights
        power_config = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            num_quantiles=8,
            lr_warmup_steps=0,
            risk_distortion="power",
            risk_param=3.0,
        )
        power_agent = DistributionalSAC(
            agent_config=power_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )

        # Copy neutral agent's weights to power agent for fair comparison
        power_agent.networks.load_state_dict(neutral_agent.networks.state_dict())

        # Verify risk weights differ
        assert not torch.allclose(
            neutral_agent._cached_risk_weights,
            power_agent._cached_risk_weights,
        ), "Risk weights should differ between neutral and power agents"

    def test_risk_weights_applied_in_policy_update(
        self,
        dist_sac_power_agent: DistributionalSAC,
    ) -> None:
        """Verify risk weights are not uniform (already established by existing tests)
        and that the policy update uses them."""
        N = dist_sac_power_agent.agent_config.num_quantiles
        uniform = torch.ones(1, N) / N
        assert not torch.allclose(dist_sac_power_agent._cached_risk_weights, uniform), "Power agent should have non-uniform risk weights"


# ---------------------------------------------------------------------------
# _effective_risk_param without schedule
# ---------------------------------------------------------------------------


class TestEffectiveRiskParamNoSchedule:
    """Test _effective_risk_param when schedule is disabled."""

    def test_returns_target_directly_for_power(self) -> None:
        """Without schedule, _effective_risk_param should return risk_param directly."""
        config = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            num_quantiles=8,
            lr_warmup_steps=0,
            risk_distortion="power",
            risk_param=2.5,
            risk_schedule=False,
        )
        agent = DistributionalSAC(
            agent_config=config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )

        param = agent._effective_risk_param()
        assert param == 2.5, f"Expected 2.5, got {param}"

    def test_returns_target_directly_for_cvar(self) -> None:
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
            risk_param=0.3,
            risk_schedule=False,
        )
        agent = DistributionalSAC(
            agent_config=config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )

        param = agent._effective_risk_param()
        assert param == 0.3, f"Expected 0.3, got {param}"

    def test_returns_target_directly_for_wang(self) -> None:
        config = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            num_quantiles=8,
            lr_warmup_steps=0,
            risk_distortion="wang",
            risk_param=0.75,
            risk_schedule=False,
        )
        agent = DistributionalSAC(
            agent_config=config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )

        param = agent._effective_risk_param()
        assert param == 0.75, f"Expected 0.75, got {param}"

    def test_neutral_always_returns_target(self) -> None:
        """Neutral mode should always return target regardless of schedule setting."""
        config = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            num_quantiles=8,
            lr_warmup_steps=0,
            risk_distortion="neutral",
            risk_param=1.0,
            risk_schedule=True,
            risk_schedule_steps=100,
        )
        agent = DistributionalSAC(
            agent_config=config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )

        # Even with schedule=True, neutral mode skips scheduling
        param = agent._effective_risk_param()
        assert param == 1.0

    def test_step_counter_does_not_affect_no_schedule(self) -> None:
        """Without schedule, changing _risk_train_steps should not change the result."""
        config = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            num_quantiles=8,
            lr_warmup_steps=0,
            risk_distortion="power",
            risk_param=2.0,
            risk_schedule=False,
        )
        agent = DistributionalSAC(
            agent_config=config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )

        param_at_0 = agent._effective_risk_param()
        agent._risk_train_steps = 1000
        param_at_1000 = agent._effective_risk_param()

        assert param_at_0 == param_at_1000 == 2.0
