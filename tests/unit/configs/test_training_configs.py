"""
Tests for configs.training dataclasses (TrainingConfig, EvalConfig, LeagueTrainingConfig).

These are entirely untested in the existing suite.
"""

from dataclasses import asdict


from configs.agents import SACAgentConfig
from configs.replay_buffer import ReplayBufferConfig
from configs.training import BaseConfig, TrainingConfig, EvalConfig, LeagueTrainingConfig


def _base_config_kwargs() -> dict:
    return dict(
        agent_filename="test",
        no_display=True,
        log_level="INFO",
        file_logging=False,
        opponent_model_dir="/models",
        opponent_model_filename="opp.pth",
        apply_custom_opponent=False,
    )


def _agent_config() -> SACAgentConfig:
    return SACAgentConfig(
        agent_mode="SAC",
        agent_filename="test",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
    )


def _replay_buffer_config() -> ReplayBufferConfig:
    return ReplayBufferConfig(buffer_name="standard", buffer_size=10000)


def _training_config_kwargs(**overrides: object) -> dict:
    kw = {
        **_base_config_kwargs(),
        "agent": _agent_config(),
        "replay_buffer": _replay_buffer_config(),
        "batch_size": 64,
        "optimize": False,
        "n_trials": 10,
        "warmup_steps": 1000,
        "timesteps": 100000,
        "train_frequency": 1,
        "checkpoint_frequency": 5000,
        "action_repeats": 1,
        "num_workers": 1,
    }
    kw.update(overrides)
    return kw


class TestBaseConfig:
    def test_creation(self) -> None:
        cfg = BaseConfig(**_base_config_kwargs())
        assert cfg.agent_filename == "test"
        assert cfg.no_display is True
        assert cfg.log_level == "INFO"
        assert cfg.file_logging is False
        assert cfg.opponent_model_dir == "/models"
        assert cfg.opponent_model_filename == "opp.pth"
        assert cfg.apply_custom_opponent is False


class TestTrainingConfig:
    def test_creation(self) -> None:
        cfg = TrainingConfig(**_training_config_kwargs())
        assert isinstance(cfg, TrainingConfig)
        assert cfg.batch_size == 64
        assert cfg.timesteps == 100000

    def test_inherits_base_config(self) -> None:
        cfg = TrainingConfig(**_training_config_kwargs())
        assert isinstance(cfg, BaseConfig)
        assert hasattr(cfg, "no_display")
        assert hasattr(cfg, "log_level")
        assert hasattr(cfg, "file_logging")

    def test_agent_field(self) -> None:
        cfg = TrainingConfig(**_training_config_kwargs())
        assert isinstance(cfg.agent, SACAgentConfig)

    def test_replay_buffer_field(self) -> None:
        cfg = TrainingConfig(**_training_config_kwargs())
        assert isinstance(cfg.replay_buffer, ReplayBufferConfig)

    def test_serialization_roundtrip(self) -> None:
        cfg = TrainingConfig(**_training_config_kwargs())
        d = asdict(cfg)
        # We can reconstruct sub-dataclasses manually
        d["agent"] = SACAgentConfig(**d["agent"])
        d["replay_buffer"] = ReplayBufferConfig(**d["replay_buffer"])
        cfg2 = TrainingConfig(**d)
        assert cfg == cfg2


class TestEvalConfig:
    def test_creation(self) -> None:
        cfg = EvalConfig(
            **_base_config_kwargs(),
            run_path="wandb/runs/xyz",
            download_dir="/tmp/models",
            tag="best",
        )
        assert isinstance(cfg, EvalConfig)
        assert cfg.run_path == "wandb/runs/xyz"
        assert cfg.download_dir == "/tmp/models"
        assert cfg.tag == "best"

    def test_inherits_base_config(self) -> None:
        cfg = EvalConfig(
            **_base_config_kwargs(),
            run_path="path",
            download_dir="/dir",
            tag="latest",
        )
        assert isinstance(cfg, BaseConfig)
        assert hasattr(cfg, "no_display")

    def test_serialization_roundtrip(self) -> None:
        cfg = EvalConfig(
            **_base_config_kwargs(),
            run_path="p",
            download_dir="/d",
            tag="t",
        )
        d = asdict(cfg)
        cfg2 = EvalConfig(**d)
        assert cfg == cfg2


class TestLeagueTrainingConfig:
    def test_creation(self) -> None:
        cfg = LeagueTrainingConfig(
            **_training_config_kwargs(),
            opponent_pool_size=10,
            initial_elo=1000.0,
            k_factor=32.0,
            pfsp_epsilon=0.1,
            main_agent_snapshot_frequency=5000,
            main_agent_id=0,
            main_exploiter_reset_win_rate_threshold=0.7,
            main_exploiter_min_games_before_reset=50,
            league_exploiter_snapshot_win_rate_threshold=0.6,
            league_exploiter_min_games_before_snapshot=100,
            eval_episodes=10,
            eval_frequency=1000,
            enable_main_exploiter=True,
            enable_league_exploiter=False,
            disable_snapshots=False,
        )
        assert isinstance(cfg, LeagueTrainingConfig)
        assert cfg.opponent_pool_size == 10
        assert cfg.initial_elo == 1000.0
        assert cfg.k_factor == 32.0

    def test_inherits_training_config(self) -> None:
        cfg = LeagueTrainingConfig(
            **_training_config_kwargs(),
            opponent_pool_size=5,
            initial_elo=1200.0,
            k_factor=16.0,
            pfsp_epsilon=0.05,
            main_agent_snapshot_frequency=1000,
            main_agent_id=1,
            main_exploiter_reset_win_rate_threshold=0.8,
            main_exploiter_min_games_before_reset=30,
            league_exploiter_snapshot_win_rate_threshold=0.5,
            league_exploiter_min_games_before_snapshot=50,
            eval_episodes=5,
            eval_frequency=500,
            enable_main_exploiter=False,
            enable_league_exploiter=True,
            disable_snapshots=True,
        )
        assert isinstance(cfg, TrainingConfig)
        assert isinstance(cfg, BaseConfig)
        assert cfg.batch_size == 64  # inherited from TrainingConfig
        assert cfg.no_display is True  # inherited from BaseConfig
