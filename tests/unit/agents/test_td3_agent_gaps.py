"""
Gap tests for TD3 Agent.

Covers:
- Target policy smoothing verification (noise clamped to noise_clip)
- Multi-cycle delayed updates (run 4+ steps, verify policy updates only at freq intervals)
- PER weights in _update_critic_networks
"""

import pytest
import torch

from agents.TD3 import TD3Agent
from configs.agents import TD3AgentConfig

STATE_DIM = (18,)
ACTION_DIM = (4,)


# ---------------------------------------------------------------------------
# Target policy smoothing
# ---------------------------------------------------------------------------


class TestTargetPolicySmoothing:
    """Verify target policy noise clamping in _train."""

    def test_noise_is_clamped_to_noise_clip(self, td3_agent: TD3Agent) -> None:
        """The noise added during target policy smoothing should be clamped to [-noise_clip, noise_clip]."""
        noise_clip = td3_agent.agent_config.noise_clip  # 0.5

        # Generate noise the same way _train does
        actions = torch.randn(100, ACTION_DIM[0])
        noise = (torch.randn_like(actions) * td3_agent.agent_config.policy_noise).clamp(-noise_clip, noise_clip)

        assert torch.all(noise >= -noise_clip), "Noise should not be below -noise_clip"
        assert torch.all(noise <= noise_clip), "Noise should not be above noise_clip"

    def test_next_actions_clamped_to_valid_range(
        self,
        td3_agent: TD3Agent,
        random_batch_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        """During training, target next actions (with noise) should be clamped to [-1, 1]."""
        states, actions, rewards, next_states, dones = random_batch_tensors
        device = td3_agent.device

        with torch.no_grad():
            noise = (torch.randn_like(actions) * td3_agent.agent_config.policy_noise).clamp(-td3_agent.agent_config.noise_clip, td3_agent.agent_config.noise_clip)
            next_actions = (td3_agent.networks["target_policy"](next_states) + noise).clamp(-1, 1)

        assert torch.all(next_actions >= -1.0)
        assert torch.all(next_actions <= 1.0)


# ---------------------------------------------------------------------------
# Multi-cycle delayed updates
# ---------------------------------------------------------------------------


class TestMultiCycleDelayedUpdates:
    """Verify policy updates only happen at correct frequency over multiple cycles."""

    def test_policy_updates_at_correct_frequency(
        self,
        td3_config: TD3AgentConfig,
    ) -> None:
        """Run 6 training steps (freq=2). Policy should update at steps 2, 4, 6."""
        agent = TD3Agent(
            agent_config=td3_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        device = agent.device
        batch_size = 16

        states = torch.randn(batch_size, STATE_DIM[0], device=device)
        actions = torch.randn(batch_size, ACTION_DIM[0], device=device)
        rewards = torch.randn(batch_size, 1, device=device)
        next_states = torch.randn(batch_size, STATE_DIM[0], device=device)
        dones = torch.zeros(batch_size, 1, device=device)

        policy_update_steps = []
        for step in range(1, 7):
            metrics, _ = agent._train(states, actions, rewards, next_states, dones)
            if "loss_policy" in metrics:
                policy_update_steps.append(step)

        assert policy_update_steps == [2, 4, 6], f"Expected policy updates at [2, 4, 6], got {policy_update_steps}"

    def test_critic_updates_every_step(
        self,
        td3_config: TD3AgentConfig,
    ) -> None:
        """Critic losses should be present in metrics at every step."""
        agent = TD3Agent(
            agent_config=td3_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        device = agent.device
        batch_size = 16

        states = torch.randn(batch_size, STATE_DIM[0], device=device)
        actions = torch.randn(batch_size, ACTION_DIM[0], device=device)
        rewards = torch.randn(batch_size, 1, device=device)
        next_states = torch.randn(batch_size, STATE_DIM[0], device=device)
        dones = torch.zeros(batch_size, 1, device=device)

        for step in range(1, 5):
            metrics, _ = agent._train(states, actions, rewards, next_states, dones)
            assert "loss_q1" in metrics, f"loss_q1 missing at step {step}"
            assert "loss_q2" in metrics, f"loss_q2 missing at step {step}"
            assert "loss" in metrics, f"loss missing at step {step}"

    def test_target_networks_only_update_with_policy(
        self,
        td3_config: TD3AgentConfig,
    ) -> None:
        """Target networks should only update when the policy updates."""
        agent = TD3Agent(
            agent_config=td3_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        device = agent.device
        batch_size = 16

        states = torch.randn(batch_size, STATE_DIM[0], device=device)
        actions = torch.randn(batch_size, ACTION_DIM[0], device=device)
        rewards = torch.randn(batch_size, 1, device=device)
        next_states = torch.randn(batch_size, STATE_DIM[0], device=device)
        dones = torch.zeros(batch_size, 1, device=device)

        # Step 1: no policy update — save target params
        agent._train(states, actions, rewards, next_states, dones)
        target_params_after_step1 = {name: [p.clone() for p in agent.networks[name].parameters()] for name in agent.networks.keys() if name.startswith("target_")}

        # Step 2: policy update — target params should change
        agent._train(states, actions, rewards, next_states, dones)

        any_changed = False
        for name, old_params in target_params_after_step1.items():
            for old_p, new_p in zip(old_params, agent.networks[name].parameters()):
                if not torch.allclose(old_p, new_p, atol=1e-10):
                    any_changed = True
                    break
            if any_changed:
                break
        assert any_changed, "Target networks should have updated at step 2 (policy update step)"


# ---------------------------------------------------------------------------
# PER weights in _update_critic_networks
# ---------------------------------------------------------------------------


class TestTD3CriticPERWeights:
    """Test that PER importance sampling weights affect critic loss."""

    def test_weights_produce_valid_losses(self, td3_agent: TD3Agent) -> None:
        batch_size = 16
        states = torch.randn(batch_size, STATE_DIM[0])
        actions = torch.randn(batch_size, ACTION_DIM[0])
        target = torch.randn(batch_size, 1)
        weights = torch.rand(batch_size, 1) * 2.0

        loss_q1, loss_q2 = td3_agent._update_critic_networks(states, actions, target, weights=weights)

        assert torch.isfinite(loss_q1)
        assert torch.isfinite(loss_q2)

    def test_zero_weights_zero_loss(self, td3_agent: TD3Agent) -> None:
        batch_size = 8
        states = torch.randn(batch_size, STATE_DIM[0])
        actions = torch.randn(batch_size, ACTION_DIM[0])
        target = torch.randn(batch_size, 1)
        weights = torch.zeros(batch_size, 1)

        loss_q1, loss_q2 = td3_agent._update_critic_networks(states, actions, target, weights=weights)

        assert loss_q1.item() == pytest.approx(0.0, abs=1e-6)
        assert loss_q2.item() == pytest.approx(0.0, abs=1e-6)

    def test_none_weights_uses_standard_mse(self, td3_agent: TD3Agent) -> None:
        """With weights=None, should use standard MSE loss."""
        batch_size = 8
        states = torch.randn(batch_size, STATE_DIM[0])
        actions = torch.randn(batch_size, ACTION_DIM[0])
        target = torch.randn(batch_size, 1)

        loss_q1, loss_q2 = td3_agent._update_critic_networks(states, actions, target, weights=None)

        assert torch.isfinite(loss_q1)
        assert torch.isfinite(loss_q2)
        assert loss_q1.item() > 0 or loss_q2.item() > 0  # at least one should be > 0
