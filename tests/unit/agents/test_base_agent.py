"""
Tests for AbstractAgent and AbstractActorCriticAgent base classes.

Uses SACAgent / TD3Agent as concrete implementations to test the shared
base-class behaviour (registry, sanity checks, target init, checkpointing,
weight copying, training_step wrapper, eval, etc.).
"""

import numpy as np
import pytest
import torch
from pytest_mock import MockerFixture

from agents.SAC import SACAgent
from agents.TD3 import TD3Agent
from configs.agents import Checkpoint, SACAgentConfig

STATE_DIM = (18,)
ACTION_DIM = (4,)


# ---------------------------------------------------------------------------
# Construction & Registry
# ---------------------------------------------------------------------------


class TestAgentConstruction:
    """Verify that agents are properly constructed with correct registries."""

    def test_sac_networks_registered(self, sac_agent: SACAgent) -> None:
        """SAC should register policy + 2 critics + 2 targets = 5 networks."""
        expected = {"policy", "soft_qnet_1", "soft_qnet_2", "target_soft_qnet_1", "target_soft_qnet_2"}
        assert set(sac_agent.networks.keys()) == expected

    def test_td3_networks_registered(self, td3_agent: TD3Agent) -> None:
        """TD3 should register policy + target_policy + 2 critics + 2 targets = 6 networks."""
        expected = {"policy", "target_policy", "critic_1", "critic_2", "target_critic_1", "target_critic_2"}
        assert set(td3_agent.networks.keys()) == expected

    def test_sac_optimizers_registered(self, sac_agent: SACAgent) -> None:
        """SAC should have policy + 2 critic optimizers."""
        expected = {"policy", "soft_qnet_1", "soft_qnet_2"}
        assert set(sac_agent.optimizers.keys()) == expected

    def test_td3_optimizers_registered(self, td3_agent: TD3Agent) -> None:
        """TD3 should have policy + 2 critic optimizers."""
        expected = {"policy", "critic_1", "critic_2"}
        assert set(td3_agent.optimizers.keys()) == expected

    def test_state_action_dims_stored(self, sac_agent: SACAgent) -> None:
        assert sac_agent.state_dim == STATE_DIM
        assert sac_agent.action_dim == ACTION_DIM

    def test_device_is_set(self, sac_agent: SACAgent) -> None:
        assert sac_agent.device in (torch.device("cpu"), torch.device("cuda"))

    def test_reward_normalizer_initialized(self, sac_agent: SACAgent) -> None:
        assert sac_agent._reward_normalizer is not None
        assert sac_agent._reward_normalizer._count == 0


# ---------------------------------------------------------------------------
# Sanity Check
# ---------------------------------------------------------------------------


class TestSanityCheck:
    """Ensure _sanity_check_networks raises correctly."""

    def test_no_networks_raises(self, sac_agent: SACAgent) -> None:
        sac_agent.networks = torch.nn.ModuleDict()
        with pytest.raises(RuntimeError, match="No networks"):
            sac_agent._sanity_check_networks()

    def test_no_optimizers_raises(self, sac_agent: SACAgent) -> None:
        sac_agent.optimizers = {}
        with pytest.raises(RuntimeError, match="No optimizers"):
            sac_agent._sanity_check_networks()

    def test_no_policy_optimizer_raises(self, sac_agent: SACAgent) -> None:
        del sac_agent.optimizers["policy"]
        with pytest.raises(RuntimeError, match="policy optimizer"):
            sac_agent._sanity_check_networks()

    def test_no_policy_network_raises(self, sac_agent: SACAgent) -> None:
        del sac_agent.networks["policy"]
        with pytest.raises(RuntimeError, match="policy network"):
            sac_agent._sanity_check_networks()

    def test_valid_setup_passes(self, sac_agent: SACAgent) -> None:
        """No exception for a valid agent."""
        sac_agent._sanity_check_networks()  # should not raise


# ---------------------------------------------------------------------------
# Target Network Initialization
# ---------------------------------------------------------------------------


class TestTargetNetworks:
    """Verify target network initialization and updates."""

    def test_target_weights_equal_online_after_init(self, sac_agent: SACAgent) -> None:
        """Target networks should have identical weights to online nets after init."""
        for name in sac_agent.networks.keys():
            if name.startswith("target_"):
                online_name = name.replace("target_", "")
                for tp, op in zip(
                    sac_agent.networks[name].parameters(),
                    sac_agent.networks[online_name].parameters(),
                ):
                    assert torch.allclose(tp, op), f"Target {name} != online {online_name} after init"

    def test_initialize_target_missing_online_raises(self, sac_agent: SACAgent) -> None:
        """If a target net has no matching online net, raise RuntimeError."""
        # Register a target with no matching online net
        from agents.SAC import SoftQNetwork

        sac_agent._register_component("target_nonexistent", SoftQNetwork, ACTION_DIM, STATE_DIM)
        with pytest.raises(RuntimeError, match="no registered trained model"):
            sac_agent._initialize_target_networks()

    def test_polyak_update_moves_targets(self, sac_agent: SACAgent) -> None:
        """After _update_target_networks, targets should be different from the
        freshly initialized state if online weights changed."""
        # Save initial target params
        initial_target_params = {name: [p.clone() for p in sac_agent.networks[name].parameters()] for name in sac_agent.networks.keys() if name.startswith("target_")}
        # Perturb online networks
        with torch.no_grad():
            for name in sac_agent.networks.keys():
                if not name.startswith("target_"):
                    for p in sac_agent.networks[name].parameters():
                        p.add_(torch.randn_like(p) * 10.0)

        sac_agent._update_target_networks()

        # Target params should have moved toward online params
        for name, old_params in initial_target_params.items():
            for old_p, new_p in zip(old_params, sac_agent.networks[name].parameters()):
                assert not torch.allclose(old_p, new_p, atol=1e-6), f"Target {name} did not update after polyak averaging"


# ---------------------------------------------------------------------------
# Train/Eval Mode Switching
# ---------------------------------------------------------------------------


class TestModeSwitching:
    def test_set_model_to_train(self, sac_agent: SACAgent) -> None:
        sac_agent._set_model_to_eval()
        sac_agent._set_model_to_train()
        for name, net in sac_agent.networks.items():
            if not name.startswith("target_"):
                assert net.training, f"{name} should be in train mode"

    def test_set_model_to_eval(self, sac_agent: SACAgent) -> None:
        sac_agent._set_model_to_eval()
        for net in sac_agent.networks.values():
            assert not net.training, "All networks should be in eval mode"


# ---------------------------------------------------------------------------
# Weight Copying
# ---------------------------------------------------------------------------


class TestWeightCopying:
    def test_copy_weights_from(self, sac_agent: SACAgent, sac_config: SACAgentConfig) -> None:
        """copy_weights_from should make all network weights identical."""
        other = SACAgent(
            agent_config=sac_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        # Perturb `other` so weights differ
        with torch.no_grad():
            for p in other.networks.parameters():
                p.add_(torch.randn_like(p) * 5.0)

        sac_agent.copy_weights_from(other)

        for (n1, p1), (n2, p2) in zip(
            sac_agent.networks.named_parameters(),
            other.networks.named_parameters(),
        ):
            assert torch.allclose(p1, p2), f"Weight mismatch after copy for {n1}"


# ---------------------------------------------------------------------------
# Checkpoint Save/Load (without W&B)
# ---------------------------------------------------------------------------


class TestCheckpoint:
    def test_get_checkpoint_data_returns_checkpoint(self, sac_agent: SACAgent) -> None:
        ckpt = sac_agent._get_checkpoint_data()
        assert isinstance(ckpt, Checkpoint)
        assert ckpt.state_dim == STATE_DIM
        assert ckpt.action_dim == ACTION_DIM
        # networks_state_dict is a flat OrderedDict with keys like "policy.mlp.0.weight"
        assert any(k.startswith("policy.") for k in ckpt.networks_state_dict)
        assert "policy" in ckpt.optimizers_state_dict

    def test_load_checkpoint_restores_weights(self, sac_agent: SACAgent, sac_config: SACAgentConfig) -> None:
        """After perturbing weights and loading a checkpoint, weights should match."""
        ckpt = sac_agent._get_checkpoint_data()

        other = SACAgent(
            agent_config=sac_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        other.load_checkpoint(ckpt)

        for (_, p1), (_, p2) in zip(
            sac_agent.networks.named_parameters(),
            other.networks.named_parameters(),
        ):
            assert torch.allclose(p1, p2), "Checkpoint load did not restore weights"


# ---------------------------------------------------------------------------
# training_step Wrapper
# ---------------------------------------------------------------------------


class TestTrainingStepWrapper:
    def test_empty_batch_returns_zero(self, sac_agent: SACAgent) -> None:
        result = sac_agent.training_step(batch=None, step=0)
        assert result == 0.0

    def test_empty_list_batch_returns_zero(self, sac_agent: SACAgent) -> None:
        result = sac_agent.training_step(batch=[], step=0)
        assert result == 0.0

    def test_training_step_calls_train_and_logs(
        self,
        sac_agent: SACAgent,
        random_batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        mocker: MockerFixture,
    ) -> None:
        """training_step should call _train, log to wandb, and return (loss, td_errors)."""
        mocker.patch("wandb.log")
        loss, td_errors = sac_agent.training_step(batch=random_batch, step=1)
        assert isinstance(loss, float)
        assert isinstance(td_errors, np.ndarray)

    def test_training_step_with_weights(
        self,
        sac_agent: SACAgent,
        random_batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        mocker: MockerFixture,
    ) -> None:
        """training_step should accept importance sampling weights."""
        mocker.patch("wandb.log")
        batch_size = random_batch[0].shape[0]
        weights = torch.ones(batch_size, 1)
        loss, td_errors = sac_agent.training_step(batch=random_batch, step=1, weights=weights)
        assert isinstance(loss, float)


# ---------------------------------------------------------------------------
# Eval Without Env
# ---------------------------------------------------------------------------


class TestEvalWithoutEnv:
    def test_eval_without_env_returns_zeros(self, sac_agent: SACAgent) -> None:
        """When eval_env is None, eval should return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)."""
        avg_reward, _, _, win_ratio, _, _ = sac_agent.eval(step=0, seeds=[42])
        assert avg_reward == 0.0
        assert win_ratio == 0.0


# ---------------------------------------------------------------------------
# Bellman Targets
# ---------------------------------------------------------------------------


class TestBellmanTargets:
    def test_bellmann_target_shape(self, sac_agent: SACAgent) -> None:
        rewards = torch.randn(32, 1)
        dones = torch.zeros(32, 1)
        next_q = torch.randn(32, 1)
        target = sac_agent._compute_bellmann_target(rewards, dones, next_q)
        assert target.shape == (32, 1)

    def test_bellmann_target_terminal_state(self, sac_agent: SACAgent) -> None:
        """When done=1, the target should equal the reward (clipped)."""
        rewards = torch.tensor([[5.0]])
        dones = torch.ones(1, 1)
        next_q = torch.tensor([[100.0]])
        target = sac_agent._compute_bellmann_target(rewards, dones, next_q)
        assert torch.allclose(target, rewards)

    def test_bellmann_target_clipping(self, sac_agent: SACAgent) -> None:
        """Target should be clamped to [-q_clip, q_clip]."""
        rewards = torch.tensor([[200.0]])
        dones = torch.zeros(1, 1)
        next_q = torch.tensor([[0.0]])
        target = sac_agent._compute_bellmann_target(rewards, dones, next_q)
        q_clip = sac_agent.agent_config.q_value_clip
        assert target.item() <= q_clip
        assert target.item() >= -q_clip

    def test_soft_bellmann_target_shape(self, sac_agent: SACAgent) -> None:
        rewards = torch.randn(32, 1)
        dones = torch.zeros(32, 1)
        min_q = torch.randn(32, 1)
        log_probs = torch.randn(32, 1)
        target = sac_agent._compute_soft_bellmann_target(rewards, dones, min_q, log_probs)
        assert target.shape == (32, 1)


# ---------------------------------------------------------------------------
# LR Warmup Schedulers
# ---------------------------------------------------------------------------


class TestLRSchedulers:
    def test_no_schedulers_when_warmup_zero(self, sac_agent: SACAgent) -> None:
        """With lr_warmup_steps=0, no schedulers should be created."""
        assert len(sac_agent._lr_schedulers) == 0

    def test_schedulers_created_when_warmup_positive(self, sac_config: SACAgentConfig) -> None:
        sac_config.lr_warmup_steps = 100
        agent = SACAgent(
            agent_config=sac_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        assert len(agent._lr_schedulers) > 0
        assert "policy" in agent._lr_schedulers

    def test_step_lr_schedulers_runs(self, sac_config: SACAgentConfig) -> None:
        import warnings

        sac_config.lr_warmup_steps = 10
        agent = SACAgent(
            agent_config=sac_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )
        # Suppress expected PyTorch warning about scheduler.step() before optimizer.step();
        # in production, _step_lr_schedulers is always called after optimizer.step() inside training_step().
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Detected call of `lr_scheduler\.step\(\)` before `optimizer\.step\(\)`",
            )
            agent._step_lr_schedulers()
