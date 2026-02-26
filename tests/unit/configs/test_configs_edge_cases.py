"""
Edge case tests for config dataclasses in configs.agents and configs.replay_buffer.

Covers gaps not addressed by test_configs.py:
- Mutable default (hidden_sizes) independence between instances
- Custom field values for rarely-tested fields
- Serialization roundtrips for TD3, A-TD3, DistributionalSAC, Checkpoint
- A-TD3 all 12 default fields verification
- DistributionalSAC risk field defaults
- ReplayBufferConfig edge cases (empty dict kwargs, serialization)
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


def _sac_config(**overrides: object) -> SACAgentConfig:
    kw = dict(agent_mode="SAC", agent_filename="test", policy_lr=3e-4, critic_lr=3e-4, tau=0.005, gamma=0.99)
    kw.update(overrides)
    return SACAgentConfig(**kw)


class TestAgentCriticConfigEdgeCases:
    def test_hidden_sizes_not_shared_between_instances(self) -> None:
        """Two separate instances should have independent hidden_sizes lists."""
        cfg1 = _sac_config()
        cfg2 = _sac_config()
        cfg1.hidden_sizes.append(512)
        assert cfg2.hidden_sizes == [256, 256]

    def test_custom_hidden_sizes(self) -> None:
        cfg = _sac_config(hidden_sizes=[128])
        assert cfg.hidden_sizes == [128]

    def test_epsilon_default(self) -> None:
        cfg = _sac_config()
        assert cfg.epsilon == 1e-6

    def test_q_value_clip_default(self) -> None:
        cfg = _sac_config()
        assert cfg.q_value_clip == 100.0

    def test_normalize_rewards_default_true(self) -> None:
        cfg = _sac_config()
        assert cfg.normalize_rewards is True

    def test_lr_warmup_steps_default(self) -> None:
        cfg = _sac_config()
        assert cfg.lr_warmup_steps == 1000


class TestAgentConfigEdgeCases:
    def test_custom_eval_frequency(self) -> None:
        cfg = AgentConfig(agent_mode="SAC", agent_filename="test", eval_frequency=500)
        assert cfg.eval_frequency == 500

    def test_train_from_checkpoint_true(self) -> None:
        cfg = AgentConfig(
            agent_mode="SAC",
            agent_filename="test",
            train_from_checkpoint=True,
            load_model_path="/path/to/model.pth",
        )
        assert cfg.train_from_checkpoint is True
        assert cfg.load_model_path == "/path/to/model.pth"


class TestSACConfigEdgeCases:
    def test_target_entropy_none_default(self) -> None:
        cfg = _sac_config()
        assert cfg.target_entropy is None

    def test_alpha_lr_default(self) -> None:
        cfg = _sac_config()
        assert cfg.alpha_lr == 1e-4


class TestDistributionalSACConfigEdgeCases:
    def test_risk_distortion_default(self) -> None:
        cfg = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        assert cfg.risk_distortion == "neutral"

    def test_risk_schedule_defaults(self) -> None:
        cfg = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        assert cfg.risk_schedule is False
        assert cfg.risk_schedule_steps == 2_000_000

    def test_serialization_roundtrip(self) -> None:
        cfg = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            risk_distortion="power",
            risk_param=2.0,
        )
        d = asdict(cfg)
        cfg2 = DistributionalSACAgentConfig(**d)
        assert cfg == cfg2


class TestTD3ConfigEdgeCases:
    def test_serialization_roundtrip(self) -> None:
        cfg = TD3AgentConfig(
            agent_mode="TD3",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        d = asdict(cfg)
        cfg2 = TD3AgentConfig(**d)
        assert cfg == cfg2


class TestATD3ConfigEdgeCases:
    def test_all_defaults_verified(self) -> None:
        """Verify all 12 A-TD3-specific default values."""
        cfg = A_TD3AgentConfig(
            agent_mode="A_TD3",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
        )
        assert cfg.update_frequency == 30
        assert cfg.exploration_noise == 0.1
        assert cfg.policy_noise == 0.2
        assert cfg.noise_clip == 0.5
        assert cfg.adaptive_weights_actor is False
        assert cfg.smoothing_coeff_beta_actor == 0.99
        assert cfg.actor_weight_xi1 == 0.5
        assert cfg.actor_weight_xi2 == 1.5
        assert cfg.adaptive_weights_critic is False
        assert cfg.smoothing_coeff_beta_critic == 0.99
        assert cfg.critic_weight_eta1 == 0.5
        assert cfg.critic_weight_eta2 == 1.5

    def test_serialization_roundtrip(self) -> None:
        cfg = A_TD3AgentConfig(
            agent_mode="A_TD3",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            adaptive_weights_actor=True,
            adaptive_weights_critic=True,
        )
        d = asdict(cfg)
        cfg2 = A_TD3AgentConfig(**d)
        assert cfg == cfg2


class TestCheckpointEdgeCases:
    def test_serialization_roundtrip(self) -> None:
        agent_cfg = AgentConfig(agent_mode="SAC", agent_filename="test")
        ckpt = Checkpoint(
            agent_config=agent_cfg,
            networks_state_dict={"policy": {"w": 1}},
            optimizers_state_dict={"policy": {"lr": 0.001}},
            action_dim=(4,),
            state_dim=(18,),
        )
        d = asdict(ckpt)
        d["agent_config"] = AgentConfig(**d["agent_config"])
        ckpt2 = Checkpoint(**d)
        assert ckpt == ckpt2


class TestReplayBufferConfigEdgeCases:
    def test_empty_kwargs_dict(self) -> None:
        """kwargs={} should be valid and distinct from None."""
        cfg = ReplayBufferConfig(buffer_name="standard", buffer_size=100, kwargs={})
        assert cfg.kwargs == {}
        assert cfg.kwargs is not None

    def test_serialization_roundtrip(self) -> None:
        cfg = ReplayBufferConfig(buffer_name="per", buffer_size=500, kwargs={"alpha": 0.6})
        d = asdict(cfg)
        cfg2 = ReplayBufferConfig(**d)
        assert cfg == cfg2

    def test_zero_buffer_size_accepted_by_dataclass(self) -> None:
        """Dataclass has no validation; zero is accepted (the buffer itself rejects it)."""
        cfg = ReplayBufferConfig(buffer_name="standard", buffer_size=0)
        assert cfg.buffer_size == 0

    def test_negative_buffer_size_accepted_by_dataclass(self) -> None:
        """Dataclass has no validation; negative is accepted (the buffer itself rejects it)."""
        cfg = ReplayBufferConfig(buffer_name="standard", buffer_size=-1)
        assert cfg.buffer_size == -1
