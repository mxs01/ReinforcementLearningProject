"""
Gap tests for A-TD3 Agent.

Covers:
- Adaptive critic weight computation with accumulated TD errors
- _update_global_target_network — soft update from global
- _update_tderrors_critics accumulation
- _compute_adaptive_critics_weight with real accumulated data
"""


import pytest
import torch

from agents.A_TD3 import ATD3Agent
from configs.agents import A_TD3AgentConfig

STATE_DIM = (18,)
ACTION_DIM = (4,)


# ---------------------------------------------------------------------------
# Adaptive critic weights with accumulated TD errors
# ---------------------------------------------------------------------------


class TestAdaptiveCriticWeights:
    """Test _compute_adaptive_critics_weight with multi-step accumulation."""

    def test_critic_weights_after_accumulation(self, a_td3_agent: ATD3Agent) -> None:
        """After several updates, adaptive critic weights should deviate from 1.0."""
        # Accumulate some TD errors
        for _ in range(5):
            a_td3_agent._update_tderrors_critics(1.0, 2.0)

        w1, w2 = a_td3_agent._compute_adaptive_critics_weight(1.0, 2.0)
        # With constant errors, ratio should be ~1.0, so weights should be ~1.0
        assert 0.4 <= w1 <= 1.6, f"w1={w1} out of expected range"
        assert 0.4 <= w2 <= 1.6, f"w2={w2} out of expected range"

    def test_critic_weights_with_diverging_errors(self, a_td3_agent: ATD3Agent) -> None:
        """When current errors differ from history, weights should adjust."""
        # Build up a history with small errors
        for _ in range(10):
            a_td3_agent._update_tderrors_critics(0.1, 0.1)

        # Now feed much larger errors
        w1, w2 = a_td3_agent._compute_adaptive_critics_weight(10.0, 10.0)

        # Ratio should be large (10.0 / ~0.1 ≈ 100), so truncated weight should be at max
        assert w1 > 1.0, f"w1 should be > 1.0 with large current error, got {w1}"
        assert w2 > 1.0, f"w2 should be > 1.0 with large current error, got {w2}"

    def test_critic_weights_with_small_current_errors(self, a_td3_agent: ATD3Agent) -> None:
        """When current errors are much smaller than history, weights should be low."""
        for _ in range(10):
            a_td3_agent._update_tderrors_critics(10.0, 10.0)

        w1, w2 = a_td3_agent._compute_adaptive_critics_weight(0.01, 0.01)

        # Ratio should be small, so truncated weight should be at min
        assert w1 < 1.0, f"w1 should be < 1.0 with small current error, got {w1}"
        assert w2 < 1.0, f"w2 should be < 1.0 with small current error, got {w2}"

    def test_critic_weights_bounded(self, a_td3_agent: ATD3Agent) -> None:
        """Adaptive weights should always be in [xi1, xi2] range."""
        xi1 = a_td3_agent.agent_config.critic_weight_eta1  # 0.5
        xi2 = a_td3_agent.agent_config.critic_weight_eta2  # 1.5

        for _ in range(10):
            a_td3_agent._update_tderrors_critics(1.0, 1.0)

        # Test with extreme ratios
        w1, w2 = a_td3_agent._compute_adaptive_critics_weight(0.001, 0.001)
        assert w1 >= xi1, f"w1={w1} below minimum {xi1}"
        assert w2 >= xi1, f"w2={w2} below minimum {xi1}"

        w1, w2 = a_td3_agent._compute_adaptive_critics_weight(1000.0, 1000.0)
        assert w1 <= xi2, f"w1={w1} above maximum {xi2}"
        assert w2 <= xi2, f"w2={w2} above maximum {xi2}"


# ---------------------------------------------------------------------------
# _update_tderrors_critics accumulation
# ---------------------------------------------------------------------------


class TestTDErrorAccumulation:
    """Test _update_tderrors_critics accumulation mechanics."""

    def test_initial_state(self, a_td3_agent: ATD3Agent) -> None:
        assert a_td3_agent._tderror_critic_1 == 0.0
        assert a_td3_agent._tderror_critic_2 == 0.0
        assert a_td3_agent._tderror_critic_idx == 0

    def test_accumulation_updates_values(self, a_td3_agent: ATD3Agent) -> None:
        a_td3_agent._update_tderrors_critics(5.0, 3.0)

        beta = a_td3_agent.agent_config.smoothing_coeff_beta_critic  # 0.99
        expected_1 = beta * 0.0 + (1.0 - beta) * 5.0  # 0.05
        expected_2 = beta * 0.0 + (1.0 - beta) * 3.0  # 0.03

        assert a_td3_agent._tderror_critic_1 == pytest.approx(expected_1, abs=1e-6)
        assert a_td3_agent._tderror_critic_2 == pytest.approx(expected_2, abs=1e-6)
        assert a_td3_agent._tderror_critic_idx == 1

    def test_multiple_accumulations(self, a_td3_agent: ATD3Agent) -> None:
        """Multiple updates should follow exponential moving average formula."""
        beta = a_td3_agent.agent_config.smoothing_coeff_beta_critic

        a_td3_agent._update_tderrors_critics(5.0, 3.0)
        a_td3_agent._update_tderrors_critics(10.0, 8.0)

        # After 2 updates:
        # td1 = beta * (beta * 0 + (1-beta)*5) + (1-beta)*10
        expected_1 = beta * ((1.0 - beta) * 5.0) + (1.0 - beta) * 10.0
        # td2 = beta * (beta * 0 + (1-beta)*3) + (1-beta)*8
        expected_2 = beta * ((1.0 - beta) * 3.0) + (1.0 - beta) * 8.0

        assert a_td3_agent._tderror_critic_1 == pytest.approx(expected_1, abs=1e-6)
        assert a_td3_agent._tderror_critic_2 == pytest.approx(expected_2, abs=1e-6)
        assert a_td3_agent._tderror_critic_idx == 2


# ---------------------------------------------------------------------------
# _update_global_target_network
# ---------------------------------------------------------------------------


class TestUpdateGlobalTargetNetwork:
    """Test _update_global_target_network soft update from global."""

    def test_no_global_does_nothing(self, a_td3_agent: ATD3Agent) -> None:
        """Without a global network, _update_global_target_network should be a no-op."""
        target_params_before = {name: [p.clone() for p in a_td3_agent.networks[name].parameters()] for name in a_td3_agent.networks.keys() if name.startswith("target_")}

        a_td3_agent._update_global_target_network()

        for name, old_params in target_params_before.items():
            for old_p, new_p in zip(old_params, a_td3_agent.networks[name].parameters()):
                assert torch.allclose(old_p, new_p), f"{name} changed unexpectedly"

    def test_with_global_updates_targets(self, a_td3_config: A_TD3AgentConfig) -> None:
        """With a global network, target params should be soft-updated from global."""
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

        # Perturb global network weights to differ from worker
        with torch.no_grad():
            for p in global_net.networks["policy"].parameters():
                p.add_(torch.randn_like(p) * 5.0)
            for p in global_net.networks["critic_1"].parameters():
                p.add_(torch.randn_like(p) * 5.0)

        # Save worker target params before update
        target_params_before = {name: [p.clone() for p in worker.networks[name].parameters()] for name in worker.networks.keys() if name.startswith("target_")}

        worker._update_global_target_network()

        # Target params should have changed (soft update from global)
        any_changed = False
        for name, old_params in target_params_before.items():
            for old_p, new_p in zip(old_params, worker.networks[name].parameters()):
                if not torch.allclose(old_p, new_p, atol=1e-10):
                    any_changed = True
                    break
            if any_changed:
                break
        assert any_changed, "Target networks should have been updated from global"

    def test_soft_update_uses_tau(self, a_td3_config: A_TD3AgentConfig) -> None:
        """Verify the soft update uses tau for interpolation."""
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

        tau = a_td3_config.tau

        # Set specific values so we can verify the formula
        with torch.no_grad():
            for global_p, worker_target_p in zip(
                global_net.networks["policy"].parameters(),
                worker.networks["target_policy"].parameters(),
            ):
                global_p.fill_(10.0)
                worker_target_p.fill_(0.0)

        worker._update_global_target_network()

        # After soft update: target = tau * global + (1 - tau) * target = 0.005 * 10 + 0.995 * 0 = 0.05
        for p in worker.networks["target_policy"].parameters():
            expected = tau * 10.0
            assert torch.allclose(p, torch.full_like(p, expected), atol=1e-5), f"Expected {expected}, got {p.flatten()[0].item()}"


# ---------------------------------------------------------------------------
# Full train step with adaptive weights
# ---------------------------------------------------------------------------


class TestATD3TrainAdaptiveWeights:
    """Test that _train correctly uses adaptive weights when enabled."""

    def test_train_with_adaptive_weights_returns_weight_metrics(
        self,
        a_td3_agent: ATD3Agent,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        """With adaptive weights enabled, metrics should include weight information."""
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = a_td3_agent.device
        states, actions, rewards = states.to(device), actions.to(device), rewards.to(device)
        next_states, dones = next_states.to(device), dones.to(device)

        # Run enough steps to trigger a policy update (update_frequency=2)
        a_td3_agent._train(states, actions, rewards, next_states, dones)  # step 1
        metrics, _ = a_td3_agent._train(states, actions, rewards, next_states, dones)  # step 2

        # With adaptive weights actor enabled, metrics should have actor_weights at policy update
        assert "actor_weights" in metrics, "Should include actor_weights when adaptive_weights_actor=True"
        assert "critic_weights_1" in metrics, "Should include critic_weights when adaptive_weights_critic=True"
        assert "critic_weights_2" in metrics, "Should include critic_weights when adaptive_weights_critic=True"

    def test_train_without_adaptive_weights(self, a_td3_config: A_TD3AgentConfig) -> None:
        """With adaptive weights disabled, metrics should NOT include weight information."""
        a_td3_config.adaptive_weights_actor = False
        a_td3_config.adaptive_weights_critic = False

        agent = ATD3Agent(
            agent_config=a_td3_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
            global_network=None,
        )

        device = agent.device
        batch_size = 16
        states = torch.randn(batch_size, STATE_DIM[0], device=device)
        actions = torch.randn(batch_size, ACTION_DIM[0], device=device)
        rewards = torch.randn(batch_size, 1, device=device)
        next_states = torch.randn(batch_size, STATE_DIM[0], device=device)
        dones = torch.zeros(batch_size, 1, device=device)

        # Run enough steps to trigger a policy update
        agent._train(states, actions, rewards, next_states, dones)
        metrics, _ = agent._train(states, actions, rewards, next_states, dones)

        assert "actor_weights" not in metrics
        assert "critic_weights_1" not in metrics
        assert "critic_weights_2" not in metrics
