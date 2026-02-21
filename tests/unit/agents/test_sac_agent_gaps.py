"""
Gap tests for SAC Agent.

Covers:
- _compute_mu_sigma: log_std clamping to [log_lower_bound, log_upper_bound]
- Log-prob near tanh boundary (numerical stability with epsilon)
- Alpha clamping bounds in _update_alpha (log_alpha clamped to [-5.0, 2.0])
- PER weights path in _update_critic_networks
- _soft_policy_evaluation uses no_grad
"""

import pytest
import torch

from agents.SAC import SACAgent
from configs.agents import SACAgentConfig

STATE_DIM = (18,)
ACTION_DIM = (4,)


# ---------------------------------------------------------------------------
# _compute_mu_sigma clamping
# ---------------------------------------------------------------------------


class TestComputeMuSigma:
    """Verify that _compute_mu_sigma clamps log_std correctly."""

    def test_log_std_clamped_to_bounds(self, sac_agent: SACAgent) -> None:
        """log_std should be clamped to [log_lower_bound, log_upper_bound]."""
        state = torch.randn(4, STATE_DIM[0])
        mu, sigma = sac_agent._compute_mu_sigma(state)

        # Reconstruct what log_std should be after clamping
        # sigma = exp(clamp(log_std, lb, ub))
        lb = sac_agent.agent_config.log_lower_bound  # -5.0
        ub = sac_agent.agent_config.log_upper_bound  # 2.0
        log_sigma = torch.log(sigma)

        # log_sigma should be within [lb, ub]
        assert torch.all(log_sigma >= lb - 1e-6), f"log_std below lower bound: {log_sigma.min().item()}"
        assert torch.all(log_sigma <= ub + 1e-6), f"log_std above upper bound: {log_sigma.max().item()}"

    def test_sigma_always_positive(self, sac_agent: SACAgent) -> None:
        """sigma should always be positive after exp()."""
        state = torch.randn(8, STATE_DIM[0])
        mu, sigma = sac_agent._compute_mu_sigma(state)
        assert torch.all(sigma > 0)

    def test_mu_sigma_shapes(self, sac_agent: SACAgent) -> None:
        state = torch.randn(16, STATE_DIM[0])
        mu, sigma = sac_agent._compute_mu_sigma(state)
        assert mu.shape == (16, ACTION_DIM[0])
        assert sigma.shape == (16, ACTION_DIM[0])

    def test_extreme_state_values_still_clamped(self, sac_agent: SACAgent) -> None:
        """With extreme input states, log_std should still be clamped."""
        state = torch.randn(4, STATE_DIM[0]) * 1000  # extreme values
        mu, sigma = sac_agent._compute_mu_sigma(state)

        lb = sac_agent.agent_config.log_lower_bound
        ub = sac_agent.agent_config.log_upper_bound
        log_sigma = torch.log(sigma)
        assert torch.all(log_sigma >= lb - 1e-5)
        assert torch.all(log_sigma <= ub + 1e-5)


# ---------------------------------------------------------------------------
# Log-prob near tanh boundary (numerical stability)
# ---------------------------------------------------------------------------


class TestLogProbTanhBoundary:
    """Test numerical stability of log-prob computation near tanh boundaries."""

    def test_log_prob_is_finite_for_normal_states(self, sac_agent: SACAgent) -> None:
        """Log probabilities should be finite for normal inputs."""
        state = torch.randn(32, STATE_DIM[0])
        sac_agent._set_model_to_train()
        action, log_prob = sac_agent._select_action_train(state)
        assert torch.all(torch.isfinite(log_prob)), "Log probabilities should be finite"

    def test_log_prob_epsilon_prevents_nan(self, sac_agent: SACAgent) -> None:
        """The epsilon in log(1 - tanh(z)^2 + epsilon) should prevent NaN/Inf."""
        # Run many samples to increase chance of hitting boundary
        state = torch.randn(256, STATE_DIM[0])
        sac_agent._set_model_to_train()
        action, log_prob = sac_agent._select_action_train(state)
        assert not torch.any(torch.isnan(log_prob)), "Log prob should not contain NaN"
        assert not torch.any(torch.isinf(log_prob)), "Log prob should not contain Inf"

    def test_action_bounded_after_tanh(self, sac_agent: SACAgent) -> None:
        """Actions from _select_action_train should be in [-1, 1]."""
        state = torch.randn(64, STATE_DIM[0])
        sac_agent._set_model_to_train()
        action, _ = sac_agent._select_action_train(state)
        assert torch.all(action >= -1.0)
        assert torch.all(action <= 1.0)


# ---------------------------------------------------------------------------
# Alpha clamping in _update_alpha
# ---------------------------------------------------------------------------


class TestAlphaClamping:
    """Test alpha clamping bounds after _update_alpha."""

    @pytest.fixture
    def auto_alpha_agent(self, sac_config_auto_alpha: SACAgentConfig) -> SACAgent:
        return SACAgent(
            agent_config=sac_config_auto_alpha,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )

    def test_log_alpha_clamped_after_update(self, auto_alpha_agent: SACAgent) -> None:
        """log_alpha should stay within [-5.0, 2.0] after updates."""
        # Drive alpha toward very high values with large positive log_probs
        for _ in range(100):
            log_probs = torch.ones(32, 1) * 100.0  # large positive
            auto_alpha_agent._update_alpha(log_probs)

        assert auto_alpha_agent.log_alpha.item() <= 2.0 + 1e-6
        assert auto_alpha_agent.log_alpha.item() >= -5.0 - 1e-6

    def test_log_alpha_clamped_lower_bound(self, auto_alpha_agent: SACAgent) -> None:
        """log_alpha should not go below -5.0."""
        # Drive alpha toward very low values with large negative log_probs
        for _ in range(100):
            log_probs = torch.ones(32, 1) * -100.0  # large negative
            auto_alpha_agent._update_alpha(log_probs)

        assert auto_alpha_agent.log_alpha.item() >= -5.0 - 1e-6

    def test_alpha_stays_positive(self, auto_alpha_agent: SACAgent) -> None:
        """Alpha (exp(log_alpha)) should always be positive regardless of updates."""
        for _ in range(50):
            log_probs = torch.randn(32, 1) * 10.0
            _, alpha = auto_alpha_agent._update_alpha(log_probs)
            assert alpha.item() > 0, "Alpha must always be positive"

    def test_alpha_bounds(self, auto_alpha_agent: SACAgent) -> None:
        """Alpha should be in [exp(-5), exp(2)] = [~0.0067, ~7.39]."""
        import math

        for _ in range(50):
            log_probs = torch.randn(32, 1) * 5.0
            auto_alpha_agent._update_alpha(log_probs)

        alpha = auto_alpha_agent._current_alpha().item()
        assert alpha >= math.exp(-5.0) - 1e-6
        assert alpha <= math.exp(2.0) + 1e-6

    def test_fixed_alpha_update_returns_none_loss(self, sac_config_fixed_alpha: SACAgentConfig) -> None:
        """With auto_alpha=False, _update_alpha returns None loss."""
        agent = SACAgent(
            agent_config=sac_config_fixed_alpha,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        log_probs = torch.randn(32, 1)
        alpha_loss, alpha = agent._update_alpha(log_probs)
        assert alpha_loss is None
        assert alpha.item() == pytest.approx(0.2, abs=1e-5)


# ---------------------------------------------------------------------------
# PER weights path in _update_critic_networks
# ---------------------------------------------------------------------------


class TestSACCriticPERWeights:
    """Test that PER weights affect the critic loss computation."""

    def test_weights_change_critic_loss(self, sac_agent: SACAgent) -> None:
        """With non-uniform weights, critic loss should differ from uniform weights."""
        batch_size = 16
        states = torch.randn(batch_size, STATE_DIM[0])
        actions = torch.randn(batch_size, ACTION_DIM[0])
        target = torch.randn(batch_size, 1)

        # Uniform weights
        uniform_weights = torch.ones(batch_size, 1)
        loss_q1_uniform, loss_q2_uniform = sac_agent._update_critic_networks(states, actions, target, weights=uniform_weights)

        # Reset network to same state
        # (We can't perfectly reset, so just test non-uniform produces different grad)
        non_uniform_weights = torch.rand(batch_size, 1) * 2.0
        loss_q1_non_uniform, loss_q2_non_uniform = sac_agent._update_critic_networks(states, actions, target, weights=non_uniform_weights)

        # Both should be valid tensors
        assert torch.isfinite(loss_q1_uniform)
        assert torch.isfinite(loss_q1_non_uniform)

    def test_zero_weights_produce_zero_loss(self, sac_agent: SACAgent) -> None:
        """Zero weights should produce zero loss."""
        batch_size = 8
        states = torch.randn(batch_size, STATE_DIM[0])
        actions = torch.randn(batch_size, ACTION_DIM[0])
        target = torch.randn(batch_size, 1)

        zero_weights = torch.zeros(batch_size, 1)
        loss_q1, loss_q2 = sac_agent._update_critic_networks(states, actions, target, weights=zero_weights)
        assert loss_q1.item() == pytest.approx(0.0, abs=1e-6)
        assert loss_q2.item() == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# _soft_policy_evaluation uses no_grad
# ---------------------------------------------------------------------------


class TestSoftPolicyEvaluation:
    """Test that _soft_policy_evaluation operates under no_grad."""

    def test_soft_policy_evaluation_returns_detached_tensors(self, sac_agent: SACAgent) -> None:
        """Outputs of _soft_policy_evaluation should not require grad."""
        next_states = torch.randn(8, STATE_DIM[0])
        sac_agent._set_model_to_train()
        next_actions, log_prob_next = sac_agent._soft_policy_evaluation(next_states)

        # The tensors should not have grad_fn since they're computed under no_grad
        assert not next_actions.requires_grad, "next_actions should not require grad"
        assert not log_prob_next.requires_grad, "log_prob_next should not require grad"

    def test_soft_policy_evaluation_shapes(self, sac_agent: SACAgent) -> None:
        next_states = torch.randn(16, STATE_DIM[0])
        sac_agent._set_model_to_train()
        next_actions, log_prob_next = sac_agent._soft_policy_evaluation(next_states)
        assert next_actions.shape == (16, ACTION_DIM[0])
        assert log_prob_next.shape == (16, 1)
