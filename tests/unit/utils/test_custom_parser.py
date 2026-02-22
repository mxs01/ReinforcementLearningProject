"""
Tests for utils.custom_parser CLI parsers.

These tests verify the subparser-based CLI architecture where agent type
is provided as a subcommand: `train.py SAC --policy_lr 1e-4`
"""

from unittest.mock import patch

import pytest

from configs import EvalConfig, LeagueTrainingConfig, TrainingConfig
from utils.custom_parser import (
    CompetitionCLIParser,
    EvalCLIParser,
    LeagueCLIParser,
    TrainingCLIParser,
)


class TestTrainingCLIParser:
    """Tests for TrainingCLIParser with subparser architecture."""

    def test_default_arguments_are_set_correctly(self) -> None:
        """Test that default arguments are set when using TD3 subparser."""
        parser = TrainingCLIParser()
        # New syntax: agent type is a subcommand, not a flag
        with patch("sys.argv", ["prog", "TD3"]):
            args = parser.parse_args()
        assert args.batch_size == 128
        assert args.warmup_steps == 5000
        assert args.timesteps == int(4e6)
        assert args.train_frequency == 1
        assert args.checkpoint_frequency == 50000
        assert args.action_repeats == 2
        assert args.agent_mode == "TD3"
        assert args.replay_buffer == "STANDARD"
        assert args.log_level == "INFO"

    def test_parse_to_dataclass_with_td3_returns_training_config(self) -> None:
        """Test that parse_to_dataclass returns correct TrainingConfig for TD3."""
        # New syntax: agent type is a subcommand
        with patch("sys.argv", ["prog", "TD3"]):
            parser = TrainingCLIParser()
            config = parser.parse_to_dataclass()
        assert isinstance(config, TrainingConfig)
        assert config.agent.agent_mode == "TD3"

    def test_parse_to_dataclass_with_sac_returns_training_config(self) -> None:
        """Test that parse_to_dataclass returns correct TrainingConfig for SAC."""
        with patch("sys.argv", ["prog", "SAC"]):
            parser = TrainingCLIParser()
            config = parser.parse_to_dataclass()
        assert isinstance(config, TrainingConfig)
        assert config.agent.agent_mode == "SAC"

    def test_parse_to_dataclass_with_ppo_returns_training_config(self) -> None:
        """Test that parse_to_dataclass returns correct TrainingConfig for PPO."""
        with patch("sys.argv", ["prog", "PPO"]):
            parser = TrainingCLIParser()
            config = parser.parse_to_dataclass()
        assert isinstance(config, TrainingConfig)
        assert config.agent.agent_mode == "PPO"
        # PPO should have rollout buffer
        assert config.rollout_buffer is not None

    def test_missing_agent_mode_raises_system_exit(self) -> None:
        """Test that missing agent subcommand causes argparse to exit."""
        with patch("sys.argv", ["prog"]):
            parser = TrainingCLIParser()
            with pytest.raises(SystemExit):
                parser.parse_args()

    def test_unrecognized_agent_mode_raises_system_exit(self) -> None:
        """Test that unrecognized agent subcommand causes argparse to exit."""
        with patch("sys.argv", ["prog", "UNKNOWN_AGENT"]):
            parser = TrainingCLIParser()
            with pytest.raises(SystemExit):
                parser.parse_args()

    def test_agent_specific_args_available(self) -> None:
        """Test that agent-specific arguments are available in subparser."""
        parser = TrainingCLIParser()
        # SAC-specific arguments like --auto_alpha
        with patch("sys.argv", ["prog", "SAC", "--auto_alpha"]):
            args = parser.parse_args()
        assert args.auto_alpha is True

    def test_ppo_specific_args_available(self) -> None:
        """Test that PPO-specific arguments are available."""
        parser = TrainingCLIParser()
        with patch("sys.argv", ["prog", "PPO", "--ppo_epochs", "5", "--clip_eps", "0.1"]):
            args = parser.parse_args()
        assert args.ppo_epochs == 5
        assert args.clip_eps == 0.1


class TestEvalCLIParser:
    """Tests for EvalCLIParser."""

    def test_default_arguments(self) -> None:
        parser = EvalCLIParser()
        with patch("sys.argv", ["prog"]):
            args = parser.parse_args()
        assert args.run_path == "53h32nuu"
        assert args.download_dir == "./downloaded_models"
        assert args.tag == "best"
        assert args.no_display is False
        assert args.log_level == "INFO"

    def test_parse_to_dataclass_returns_eval_config(self) -> None:
        with patch("sys.argv", ["prog"]):
            parser = EvalCLIParser()
            config = parser.parse_to_dataclass()
        assert isinstance(config, EvalConfig)
        assert config.run_path == "53h32nuu"
        assert config.tag == "best"


class TestCompetitionCLIParser:
    """Tests for CompetitionCLIParser."""

    def test_default_arguments(self) -> None:
        parser = CompetitionCLIParser()
        with patch("sys.argv", ["prog"]):
            args = parser.parse_args()
        assert args.model_filename == "TD3"
        assert hasattr(args, "path_downloaded_models_dir")


class TestLeagueCLIParser:
    """Tests for LeagueCLIParser with subparser architecture."""

    def test_default_arguments_including_league_specific(self) -> None:
        """Test that league-specific defaults are set correctly."""
        parser = LeagueCLIParser()
        # New syntax: agent type is a subcommand
        with patch("sys.argv", ["prog", "TD3"]):
            args = parser.parse_args()
        assert args.opponent_pool_size == 50
        assert args.initial_elo == 1000.0
        assert args.k_factor == 32.0
        assert args.pfsp_epsilon == 0.8
        assert args.main_agent_id == 0
        assert args.main_agent_snapshot_frequency == 500
        assert args.eval_episodes == 50
        assert args.enable_main_exploiter is False
        assert args.enable_league_exploiter is False
        assert args.enable_exploiters is False

    def test_enable_exploiters_sets_both_flags(self) -> None:
        """Test that --enable_exploiters sets both exploiter flags."""
        # New syntax: agent type is a subcommand
        with patch("sys.argv", ["prog", "TD3", "--enable_exploiters"]):
            parser = LeagueCLIParser()
            config = parser.parse_to_dataclass()
        assert config.enable_main_exploiter is True
        assert config.enable_league_exploiter is True

    def test_parse_to_dataclass_returns_league_training_config(self) -> None:
        """Test that parse_to_dataclass returns correct LeagueTrainingConfig."""
        # New syntax: agent type is a subcommand
        with patch("sys.argv", ["prog", "TD3"]):
            parser = LeagueCLIParser()
            config = parser.parse_to_dataclass()
        assert isinstance(config, LeagueTrainingConfig)
        assert config.agent.agent_mode == "TD3"
        assert config.opponent_pool_size == 50

    def test_parse_to_dataclass_with_sac(self) -> None:
        """Test LeagueCLIParser with SAC agent."""
        with patch("sys.argv", ["prog", "SAC"]):
            parser = LeagueCLIParser()
            config = parser.parse_to_dataclass()
        assert isinstance(config, LeagueTrainingConfig)
        assert config.agent.agent_mode == "SAC"
