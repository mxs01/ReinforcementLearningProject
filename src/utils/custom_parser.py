"""
@fileoverview: Custom Argument Parser for Training and Evaluation using subparsers.

Uses argparse subparsers to provide agent-specific CLI arguments.
Common arguments are defined once in parent parsers and inherited by subparsers.

Usage:
    # Training
    python train.py SAC --policy_lr 1e-4 --auto_alpha
    python train.py PPO --policy_lr 3e-4 --clip_eps 0.2
    
    # Get agent-specific help
    python train.py SAC --help
    python train.py PPO --help
    
    # League training
    python league_train.py SAC --opponent_pool_size 100
"""

from abc import ABC, abstractmethod
from argparse import ArgumentParser
from typing import TypeVar
import logging

from utils.constants import AVAILABLE_LOG_LEVELS, AVAILABLE_REPLAY_BUFFERS, OPPONENTS_MODEL_DIR
from risk_models import available_distortions
from configs import (
    ReplayBufferConfig,
    RolloutBufferConfig,
    TrainingConfig,
    EvalConfig,
    LeagueTrainingConfig,
)
from configs.utils import (
    AGENT_CONFIG_MAP,
    add_dataclass_arguments,
    create_agent_config,
    dataclass_from_dict,
    get_available_agents,
)
from utils.constants import DOWNLOADED_MODELS_DIR

T = TypeVar("T")


# =============================================================================
# Parent Parsers (shared arguments defined once)
# =============================================================================

def _create_common_parent() -> ArgumentParser:
    """Create parent parser with arguments common to all parsers."""
    parser = ArgumentParser(add_help=False)
    parser.add_argument(
        "--no_display",
        action="store_true",
        default=False,
        help="Disable environment rendering during evaluation.",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        choices=AVAILABLE_LOG_LEVELS,
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    )
    parser.add_argument(
        "--file_logging",
        action="store_true",
        default=False,
        help="Enable logging to a file.",
    )
    parser.add_argument(
        "--agent_filename",
        type=str,
        default="agent",
        help="Name of the file for logging purposes.",
    )
    parser.add_argument(
        "--opponent_model_dir",
        type=str,
        default=OPPONENTS_MODEL_DIR,
        help="Path to the directory containing opponent models.",
    )
    parser.add_argument(
        "--opponent_model_filename",
        type=str,
        default="SAC.pth",
        help="Filename of the opponent model to use.",
    )
    parser.add_argument(
        "--apply_custom_opponent",
        action="store_true",
        default=False,
        help="Apply a custom trained opponent in the environment.",
    )
    return parser


def _create_training_parent() -> ArgumentParser:
    """Create parent parser with training-specific arguments."""
    parser = ArgumentParser(add_help=False)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of parallel workers for training.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size for training.",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=5000,
        help="Number of warmup steps before training starts.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=int(4e6),
        help="Total number of training timesteps.",
    )
    parser.add_argument(
        "--train_frequency",
        type=int,
        default=1,
        help="Frequency of training steps.",
    )
    parser.add_argument(
        "--checkpoint_frequency",
        type=int,
        default=50000,
        help="Frequency (in steps) to save model checkpoints.",
    )
    parser.add_argument(
        "--action_repeats",
        type=int,
        default=2,
        help="Number of times to repeat each action in the environment.",
    )
    parser.add_argument(
        "--eval_episodes",
        type=int,
        default=50,
        help="Number of evaluation episodes per evaluation call.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducible training.",
    )
    parser.add_argument(
        "--wandb_group",
        type=str,
        default=None,
        help="W&B group name for experiment organization.",
    )
    parser.add_argument(
        "--wandb_name_prefix",
        type=str,
        default=None,
        help="Prefix for W&B run name.",
    )
    parser.add_argument(
        "--resume_path",
        type=str,
        default=None,
        help="Path to a local .pth checkpoint to resume training from.",
    )
    parser.add_argument(
        "--opponent_mode",
        type=str,
        default="basic",
        choices=["basic", "trained", "curriculum"],
        help="Opponent selection mode.",
    )
    parser.add_argument(
        "--curriculum",
        type=str,
        default=None,
        help="Curriculum schedule string for opponent sampling.",
    )
    parser.add_argument(
        "--selfplay_pool",
        type=str,
        default=None,
        help="Comma-separated list of self-play model paths or a directory.",
    )
    parser.add_argument(
        "--selfplay_update_every",
        type=int,
        default=200000,
        help="How often to snapshot/add self-play models.",
    )
    parser.add_argument(
        "--selfplay_max_pool",
        type=int,
        default=8,
        help="Max number of self-play models to keep.",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        default=False,
        help="Enable hyperparameter optimization.",
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=50,
        help="Number of optimization trials.",
    )
    return parser


def _create_replay_buffer_parent() -> ArgumentParser:
    """Create parent parser with replay buffer arguments."""
    parser = ArgumentParser(add_help=False)
    parser.add_argument(
        "--replay_buffer",
        type=str,
        choices=AVAILABLE_REPLAY_BUFFERS,
        default="STANDARD",
        help="Type of replay buffer to use.",
    )
    parser.add_argument(
        "--buffer_size",
        type=int,
        default=1000000,
        help="Replay buffer size.",
    )
    parser.add_argument(
        "--alpha_buffer",
        type=float,
        default=0.6,
        help="Alpha value for PER buffer (priority exponent).",
    )
    parser.add_argument(
        "--seq_length",
        type=int,
        default=1,
        help="Sequence length sampled from PER buffer.",
    )
    return parser


def _create_league_parent() -> ArgumentParser:
    """Create parent parser with league-specific arguments."""
    parser = ArgumentParser(add_help=False)
    parser.add_argument(
        "--opponent_pool_size",
        type=int,
        default=50,
        help="Opponent pool size.",
    )
    parser.add_argument(
        "--initial_elo",
        type=float,
        default=1000.0,
        help="Initial Elo rating.",
    )
    parser.add_argument(
        "--k_factor",
        type=float,
        default=32.0,
        help="Elo K-factor.",
    )
    parser.add_argument(
        "--pfsp_epsilon",
        type=float,
        default=0.8,
        help="PFSP epsilon.",
    )
    parser.add_argument(
        "--main_agent_id",
        type=int,
        default=0,
        help="Main agent ID.",
    )
    parser.add_argument(
        "--main_agent_snapshot_frequency",
        type=int,
        default=500,
        help="Snapshot frequency.",
    )
    # Main Exploiter
    parser.add_argument(
        "--main_exploiter_reset_win_rate_threshold",
        type=float,
        default=0.7,
        help="Win rate threshold to reset main exploiter.",
    )
    parser.add_argument(
        "--main_exploiter_min_games_before_reset",
        type=int,
        default=100,
        help="Minimum games before main exploiter reset.",
    )
    # League Exploiter
    parser.add_argument(
        "--league_exploiter_snapshot_win_rate_threshold",
        type=float,
        default=0.7,
        help="Win rate threshold for league exploiter snapshot.",
    )
    parser.add_argument(
        "--league_exploiter_min_games_before_snapshot",
        type=int,
        default=200,
        help="Minimum games before league exploiter snapshot.",
    )
    # League toggles
    parser.add_argument(
        "--enable_main_exploiter",
        action="store_true",
        default=False,
        help="Enable main exploiter.",
    )
    parser.add_argument(
        "--main_avoid_live_exploiters",
        action="store_true",
        default=False,
        help="Main agent avoids live exploiters.",
    )
    parser.add_argument(
        "--timesteps_main_only",
        action="store_true",
        default=False,
        help="Only count main agent timesteps.",
    )
    parser.add_argument(
        "--enable_league_exploiter",
        action="store_true",
        default=False,
        help="Enable league exploiter.",
    )
    parser.add_argument(
        "--enable_exploiters",
        action="store_true",
        default=False,
        help="Enable both exploiters.",
    )
    parser.add_argument(
        "--disable_snapshots",
        action="store_true",
        default=False,
        help="Disable agent snapshots.",
    )
    parser.add_argument(
        "--main_baseline_mix",
        action="store_true",
        default=False,
        help="Mix baseline opponents for main agent.",
    )
    parser.add_argument(
        "--main_baseline_weak_pct",
        type=float,
        default=0.25,
        help="Percentage of weak baseline opponents.",
    )
    parser.add_argument(
        "--main_baseline_strong_pct",
        type=float,
        default=0.15,
        help="Percentage of strong baseline opponents.",
    )
    parser.add_argument(
        "--main_exploiter_snapshot_on_reset",
        action="store_true",
        default=False,
        help="Snapshot main exploiter on reset.",
    )
    parser.add_argument(
        "--main_live_exploiter_pct",
        type=float,
        default=0.0,
        help="Percentage of live exploiter matches.",
    )
    parser.add_argument(
        "--main_bandpass_sampling",
        action="store_true",
        default=False,
        help="Use bandpass sampling for main agent.",
    )
    parser.add_argument(
        "--main_bandpass_low",
        type=float,
        default=0.30,
        help="Lower bound for bandpass sampling.",
    )
    parser.add_argument(
        "--main_bandpass_high",
        type=float,
        default=0.70,
        help="Upper bound for bandpass sampling.",
    )
    parser.add_argument(
        "--main_bandpass_alpha",
        type=float,
        default=2.0,
        help="Alpha for bandpass sampling.",
    )
    parser.add_argument(
        "--eval_frequency",
        type=int,
        default=10000,
        help="Evaluation frequency in league training.",
    )
    return parser


# Create singleton parent parsers (created once, reused)
_COMMON_PARENT = _create_common_parent()
_TRAINING_PARENT = _create_training_parent()
_REPLAY_BUFFER_PARENT = _create_replay_buffer_parent()
_LEAGUE_PARENT = _create_league_parent()


# =============================================================================
# CLI Parsers
# =============================================================================

class BaseCLIParser(ArgumentParser, ABC):
    """Base class for CLI parsers."""

    def __init__(self, description: str):
        super().__init__(description=description)

    @abstractmethod
    def parse_to_dataclass(self) -> T:
        raise NotImplementedError("This method should be implemented in subclasses.")


class TrainingCLIParser(BaseCLIParser):
    """CLI Parser for training with agent-specific subparsers.
    
    Usage:
        python train.py SAC --policy_lr 1e-4 --auto_alpha
        python train.py PPO --policy_lr 3e-4 --ppo_epochs 10
    """

    def __init__(self, description: str = "Training CLI with agent-specific arguments."):
        super().__init__(description=description)
        
        # Create subparsers for each agent type
        subparsers = self.add_subparsers(
            dest="agent_mode",
            title="agent",
            description="Choose an agent type",
            help="Available agents",
            required=True,
            parser_class=ArgumentParser,
        )
        
        # Create a subparser for each agent type, inheriting from parent parsers
        for agent_name, config_cls in AGENT_CONFIG_MAP.items():
            sub = subparsers.add_parser(
                agent_name,
                help=f"Train {agent_name} agent",
                description=f"Training arguments for {agent_name}",
                parents=[_COMMON_PARENT, _TRAINING_PARENT, _REPLAY_BUFFER_PARENT],
            )
            self._add_agent_specific_arguments(sub, agent_name, config_cls)

    def _add_agent_specific_arguments(
        self, parser: ArgumentParser, agent_name: str, agent_config_cls: type
    ) -> None:
        """Add agent-specific arguments to a subparser."""
        # PPO-specific: Rollout buffer arguments
        if agent_name == "PPO":
            parser.add_argument(
                "--rollout_buffer_name",
                type=str,
                default="ROLLOUT_BUFFER",
                help="Rollout buffer registry key.",
            )
            parser.add_argument(
                "--rollout_len",
                type=int,
                default=2048,
                help="Number of steps per PPO rollout.",
            )
        
        # Auto-generate agent-specific arguments from dataclass
        exclude_fields = {
            "agent_mode",  # Set automatically from subparser
            "agent_filename",  # Already in common parent
            "train_from_checkpoint",
            "load_model_path",
            "eval_frequency",  # We have eval_episodes instead
        }
        
        add_dataclass_arguments(parser, agent_config_cls, exclude=exclude_fields)

    def parse_to_dataclass(self) -> TrainingConfig:
        """Parse CLI arguments and create TrainingConfig."""
        args = vars(self.parse_args())
        agent_mode = args["agent_mode"]
        
        # Create agent config using the utility
        agent_config = create_agent_config(agent_mode, args.copy())
        
        # Create replay buffer config
        replay_buffer_config = ReplayBufferConfig(
            buffer_name=args.get("replay_buffer", "STANDARD"),
            buffer_size=args.get("buffer_size", 1000000),
        )
        
        # Create rollout buffer config (PPO only)
        rollout_buffer_config = None
        if agent_mode == "PPO":
            rollout_buffer_config = RolloutBufferConfig(
                buffer_name=args.get("rollout_buffer_name", "ROLLOUT_BUFFER"),
                rollout_len=args.get("rollout_len", 2048),
                kwargs={
                    "gamma": getattr(agent_config, "gamma", 0.99),
                    "gae_lambda": getattr(agent_config, "gae_lambda", 0.95),
                },
            )
        
        # Create TrainingConfig using dataclass_from_dict
        training_args = {
            **args,
            "agent": agent_config,
            "replay_buffer": replay_buffer_config,
            "rollout_buffer": rollout_buffer_config,
        }
        
        return dataclass_from_dict(TrainingConfig, training_args)


class EvalCLIParser(BaseCLIParser):
    """CLI Parser for evaluation."""

    def __init__(self):
        super().__init__(description="Argument Parser for the evaluation script.")
        # Inherit common arguments from parent
        self._inherit_from_parent(_COMMON_PARENT)
        
        self.add_argument(
            "--run_path",
            type=str,
            default="53h32nuu",
            help="Run path (copied from W&B) to load the trained agent.",
        )
        self.add_argument(
            "--download_dir",
            type=str,
            default="./downloaded_models",
            help="Directory to download the model artifacts.",
        )
        self.add_argument(
            "--tag",
            type=str,
            default="best",
            help="Tag of the artifact to download.",
        )

    def _inherit_from_parent(self, parent: ArgumentParser) -> None:
        """Copy arguments from parent parser (since we can't use parents= on main parser)."""
        for action in parent._actions:
            if action.dest == "help":
                continue
            # Copy the action
            self._add_action(action)

    def parse_to_dataclass(self) -> EvalConfig:
        """Parse CLI arguments and create EvalConfig."""
        known_args, unknown_args = self.parse_known_args()

        if unknown_args:
            logging.warning(f"Unknown arguments ignored in eval parser: {unknown_args}")
        
        args = vars(known_args)
        args.pop("num_workers", None)  # Not used for evaluation
        
        return dataclass_from_dict(EvalConfig, args)


class CompetitionCLIParser(ArgumentParser):
    """CLI Parser for competition scripts."""

    def __init__(self):
        super().__init__(description="Argument Parser for the competition script.")
        self.add_argument(
            "--path_downloaded_models_dir",
            type=str,
            default=DOWNLOADED_MODELS_DIR,
            help="Path to the directory containing downloaded models.",
        )
        self.add_argument(
            "--model_filename",
            type=str,
            default="TD3",
            help="Model file name to use for the competition.",
        )


class LeagueCLIParser(BaseCLIParser):
    """CLI Parser for league-based training with agent-specific subparsers.
    
    Usage:
        python league_train.py SAC --opponent_pool_size 100 --enable_main_exploiter
        python league_train.py PPO --opponent_pool_size 50 --main_baseline_mix
    """

    def __init__(self, description: str = "League training CLI with agent-specific arguments."):
        super().__init__(description=description)
        
        # Create subparsers for each agent type
        subparsers = self.add_subparsers(
            dest="agent_mode",
            title="agent",
            description="Choose an agent type",
            help="Available agents",
            required=True,
            parser_class=ArgumentParser,
        )
        
        # Create a subparser for each agent type, inheriting from all parent parsers
        for agent_name, config_cls in AGENT_CONFIG_MAP.items():
            sub = subparsers.add_parser(
                agent_name,
                help=f"Train {agent_name} agent in league",
                description=f"League training arguments for {agent_name}",
                parents=[_COMMON_PARENT, _TRAINING_PARENT, _REPLAY_BUFFER_PARENT, _LEAGUE_PARENT],
            )
            self._add_agent_specific_arguments(sub, agent_name, config_cls)

    def _add_agent_specific_arguments(
        self, parser: ArgumentParser, agent_name: str, agent_config_cls: type
    ) -> None:
        """Add agent-specific arguments to a subparser."""
        # PPO-specific: Rollout buffer arguments
        if agent_name == "PPO":
            parser.add_argument(
                "--rollout_buffer_name",
                type=str,
                default="ROLLOUT_BUFFER",
                help="Rollout buffer registry key.",
            )
            parser.add_argument(
                "--rollout_len",
                type=int,
                default=2048,
                help="Number of steps per PPO rollout.",
            )
        
        # Auto-generate agent-specific arguments from dataclass
        exclude_fields = {
            "agent_mode",  # Set automatically from subparser
            "agent_filename",  # Already in common parent
            "train_from_checkpoint",
            "load_model_path",
            "eval_frequency",  # Already in league parent
        }
        
        add_dataclass_arguments(parser, agent_config_cls, exclude=exclude_fields)

    def parse_to_dataclass(self) -> LeagueTrainingConfig:
        """Parse CLI arguments and create LeagueTrainingConfig."""
        args = vars(self.parse_args())
        agent_mode = args["agent_mode"]
        
        # Handle enable_exploiters shortcut
        if args.get("enable_exploiters"):
            args["enable_main_exploiter"] = True
            args["enable_league_exploiter"] = True
        args.pop("enable_exploiters", None)
        
        # Create agent config
        agent_config = create_agent_config(agent_mode, args.copy())
        
        # Create replay buffer config
        replay_buffer_config = ReplayBufferConfig(
            buffer_name=args.get("replay_buffer", "STANDARD"),
            buffer_size=args.get("buffer_size", 1000000),
        )
        
        # Create rollout buffer config (PPO only)
        rollout_buffer_config = None
        if agent_mode == "PPO":
            rollout_buffer_config = RolloutBufferConfig(
                buffer_name=args.get("rollout_buffer_name", "ROLLOUT_BUFFER"),
                rollout_len=args.get("rollout_len", 2048),
                kwargs={
                    "gamma": getattr(agent_config, "gamma", 0.99),
                    "gae_lambda": getattr(agent_config, "gae_lambda", 0.95),
                },
            )
        
        # Create LeagueTrainingConfig
        league_args = {
            **args,
            "agent": agent_config,
            "replay_buffer": replay_buffer_config,
            "rollout_buffer": rollout_buffer_config,
        }
        
        return dataclass_from_dict(LeagueTrainingConfig, league_args)
