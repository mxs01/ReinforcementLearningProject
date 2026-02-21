"""
Tests for utils.custom_parser CLI parsers.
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
    """Tests for TrainingCLIParser."""

    def test_default_arguments_are_set_correctly(self) -> None:
        parser = TrainingCLIParser()
        with patch("sys.argv", ["prog", "--agent_mode", "TD3"]):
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
        with patch("sys.argv", ["prog", "--agent_mode", "TD3"]):
            parser = TrainingCLIParser()
            config = parser.parse_to_dataclass()
        assert isinstance(config, TrainingConfig)
        assert config.agent.agent_mode == "TD3"

    def test_missing_agent_mode_raises_value_error(self) -> None:
        with patch("sys.argv", ["prog", "--agent_mode", ""]):
            # empty string is not in AVAILABLE_AGENTS
            parser = TrainingCLIParser()
            with pytest.raises(ValueError):
                parser.parse_to_dataclass()

    def test_unrecognized_agent_mode_raises_value_error(self) -> None:
        with patch("sys.argv", ["prog", "--agent_mode", "UNKNOWN_AGENT"]):
            parser = TrainingCLIParser()
            with pytest.raises(ValueError, match="not recognized"):
                parser.parse_to_dataclass()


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
    """Tests for LeagueCLIParser."""

    def test_default_arguments_including_league_specific(self) -> None:
        parser = LeagueCLIParser()
        with patch("sys.argv", ["prog", "--agent_mode", "TD3"]):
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
        # Overridden default from TrainingCLIParser
        assert args.eval_frequency == 10000

    def test_enable_exploiters_sets_both_flags(self) -> None:
        with patch("sys.argv", ["prog", "--agent_mode", "TD3", "--enable_exploiters"]):
            parser = LeagueCLIParser()
            config = parser.parse_to_dataclass()
        assert config.enable_main_exploiter is True
        assert config.enable_league_exploiter is True

    def test_parse_to_dataclass_returns_league_training_config(self) -> None:
        with patch("sys.argv", ["prog", "--agent_mode", "TD3"]):
            parser = LeagueCLIParser()
            config = parser.parse_to_dataclass()
        assert isinstance(config, LeagueTrainingConfig)
        assert config.agent.agent_mode == "TD3"
        assert config.opponent_pool_size == 50
