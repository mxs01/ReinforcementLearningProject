"""
Tests for configuration dataclasses.
"""

from dataclasses import asdict

from configs.agents import (
    AgentConfig,
    SACAgentConfig,
    TD3AgentConfig,
    A_TD3AgentConfig,
    DistributionalSACAgentConfig,
    Checkpoint,
)
from configs.replay_buffer import ReplayBufferConfig


class TestAgentConfig:
    def test_base_config_fields(self) -> None:
        cfg = AgentConfig(agent_mode="SAC", agent_filename="test")
        assert cfg.agent_mode == "SAC"
        assert cfg.agent_filename == "test"
        assert cfg.train_from_checkpoint is False
        assert cfg.load_model_path is None
        assert cfg.eval_frequency == 1000

    def test_actor_critic_config_inheritance(self) -> None:
        cfg = SACAgentConfig(
            agent_mode="SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        # Should have base fields
        assert hasattr(cfg, "agent_mode")
        # And actor-critic specific fields
        assert cfg.policy_lr == 3e-4
        assert cfg.gamma == 0.99
        assert cfg.hidden_sizes == [256, 256]
        assert cfg.grad_clip_norm == 1.0

    def test_sac_config_defaults(self) -> None:
        cfg = SACAgentConfig(
            agent_mode="SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        assert cfg.alpha == 0.2
        assert cfg.auto_alpha is True
        assert cfg.alpha_init == 0.5
        assert cfg.log_lower_bound == -5.0
        assert cfg.log_upper_bound == 2.0

    def test_td3_config_defaults(self) -> None:
        cfg = TD3AgentConfig(
            agent_mode="TD3",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        assert cfg.exploration_noise == 0.1
        assert cfg.policy_noise == 0.2
        assert cfg.noise_clip == 0.5
        assert cfg.policy_update_freq == 2

    def test_a_td3_config_defaults(self) -> None:
        cfg = A_TD3AgentConfig(
            agent_mode="A_TD3",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        assert cfg.update_frequency == 30
        assert cfg.adaptive_weights_actor is False
        assert cfg.adaptive_weights_critic is False

    def test_distributional_sac_inherits_sac(self) -> None:
        cfg = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        assert cfg.num_quantiles == 32
        # Inherits SAC fields
        assert cfg.auto_alpha is True

    def test_config_serialization_roundtrip(self) -> None:
        cfg = SACAgentConfig(
            agent_mode="SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        d = asdict(cfg)
        cfg2 = SACAgentConfig(**d)
        assert cfg == cfg2


class TestReplayBufferConfig:
    def test_basic_fields(self) -> None:
        cfg = ReplayBufferConfig(buffer_name="standard", buffer_size=1000)
        assert cfg.buffer_name == "standard"
        assert cfg.buffer_size == 1000
        assert cfg.kwargs is None

    def test_with_kwargs(self) -> None:
        cfg = ReplayBufferConfig(buffer_name="prioritized", buffer_size=500, kwargs={"alpha": 0.5})
        assert cfg.kwargs == {"alpha": 0.5}


class TestCheckpointConfig:
    def test_checkpoint_fields(self) -> None:
        cfg = AgentConfig(agent_mode="SAC", agent_filename="test")
        ckpt = Checkpoint(
            agent_config=cfg,
            networks_state_dict={"policy": {}},
            optimizers_state_dict={"policy": {}},
            action_dim=(4,),
            state_dim=(18,),
        )
        assert ckpt.agent_config == cfg
        assert ckpt.action_dim == (4,)
        assert ckpt.state_dim == (18,)
