"""
@fileoverview Module that contains all dataclass configurations for the training and evaluation.

Each field can have metadata with a "help" key that is used for CLI argument descriptions.
"""

from dataclasses import dataclass, field
from typing import Literal, Optional

from .agents import AgentConfig
from .replay_buffer import ReplayBufferConfig, RolloutBufferConfig


@dataclass
class BaseConfig:
    """Base Configuration for both Training and Evaluation

    Attributes:
        agent_filename (str): Name of the file for logging purposes.
        no_display (bool): Flag to disable environment rendering during evaluation.
        log_level (str): Logging level as string.
        file_logging (bool): Enable logging to a file.
    """

    agent_filename: str = field(metadata={"help": "Name of the file for logging purposes"})
    no_display: bool = field(metadata={"help": "Disable environment rendering during evaluation"})
    log_level: str = field(metadata={"help": "Logging level (DEBUG, INFO, WARNING, ERROR)"})
    file_logging: bool = field(metadata={"help": "Enable logging to a file"})
    opponent_model_dir: str = field(metadata={"help": "Path to the directory containing opponent models"})
    opponent_model_filename: str = field(metadata={"help": "Filename of the opponent model to use"})
    apply_custom_opponent: bool = field(metadata={"help": "Apply a custom trained opponent in the environment"})


@dataclass
class TrainingConfig(BaseConfig):
    """Configuration dataclass for Training

    Attributes:
        agent (AgentConfig): Configuration for the agent.
        replay_buffer (ReplayBufferConfig): Configuration for the replay buffer.
        batch_size (int): Batch size for training.
        optimize (bool): Flag to enable/disable optimization.
        n_trials (int): Number of trials for Optuna optimization.
        warmup_steps (int): Number of warmup steps before training starts.
        timesteps (int): Total number of training timesteps.
        train_frequency (int): Frequency of training steps.
        checkpoint_frequency (int): Frequency to save model checkpoints.
        action_repeats (int): Number of times to repeat each action in the environment.
        num_workers (int): Number of parallel workers for training.
    """

    agent: AgentConfig = field(metadata={"help": "Agent configuration (auto-populated)"})
    replay_buffer: ReplayBufferConfig = field(metadata={"help": "Replay buffer configuration"})
    batch_size: int = field(metadata={"help": "Batch size for training"})
    optimize: bool = field(metadata={"help": "Enable Optuna hyperparameter optimization"})
    n_trials: int = field(metadata={"help": "Number of trials for Optuna optimization"})
    warmup_steps: int = field(metadata={"help": "Number of warmup steps before training starts"})
    timesteps: int = field(metadata={"help": "Total number of training timesteps"})
    train_frequency: int = field(metadata={"help": "Frequency of training steps"})
    checkpoint_frequency: int = field(metadata={"help": "Frequency (in steps) to save model checkpoints"})
    action_repeats: int = field(metadata={"help": "Number of times to repeat each action in the environment"})
    num_workers: int = field(metadata={"help": "Number of parallel workers for training"})
    seed: int = field(default=0, metadata={"help": "Random seed for reproducible training"})
    eval_episodes: int = field(default=20, metadata={"help": "Number of evaluation episodes per evaluation call"})
    rollout_buffer: Optional[RolloutBufferConfig] = field(
        default=None,
        metadata={"help": "Rollout buffer configuration (PPO only)"},
    )
    wandb_group: Optional[str] = field(
        default=None,
        metadata={"help": "W&B group name for experiment organization"},
    )
    wandb_name_prefix: Optional[str] = field(
        default=None,
        metadata={"help": "Prefix for W&B run name"},
    )
    resume_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a local .pth checkpoint to resume training from"},
    )
    opponent_mode: Literal["basic", "trained", "curriculum"] = field(
        default="basic",
        metadata={"help": "Opponent selection mode: basic, trained, or curriculum"},
    )
    curriculum: Optional[str] = field(
        default=None,
        metadata={"help": "Curriculum schedule string for opponent sampling"},
    )
    selfplay_pool: Optional[str] = field(
        default=None,
        metadata={"help": "Comma-separated list of self-play model paths or a directory"},
    )
    selfplay_update_every: int = field(
        default=200000,
        metadata={"help": "How often to snapshot/add self-play models"},
    )
    selfplay_max_pool: int = field(
        default=8,
        metadata={"help": "Max number of self-play models to keep"},
    )


@dataclass
class EvalConfig(BaseConfig):
    """Configuration dataclass for Evaluation

    Attributes:
        run_path (str): Path to the training run to evaluate.
        download_dir (str): Directory to download models/artifacts.
        tag (str): Alias tag for the model version.
    """

    run_path: str = field(metadata={"help": "Run path (copied from W&B) to load the trained agent"})
    download_dir: str = field(metadata={"help": "Directory to download the model artifacts"})
    tag: str = field(metadata={"help": "Tag of the artifact to download (e.g., 'best', 'latest')"})


@dataclass
class LeagueTrainingConfig(TrainingConfig):
    """Configuration for league-based training with AlphaStar-inspired architecture."""

    # League structure
    opponent_pool_size: int = field(
        default=50,
        metadata={"help": "Size of the opponent pool in the league"},
    )
    initial_elo: float = field(
        default=1000.0,
        metadata={"help": "Initial Elo rating for agents in the league"},
    )
    k_factor: float = field(
        default=32.0,
        metadata={"help": "K-factor for Elo rating updates in the league"},
    )
    pfsp_epsilon: float = field(
        default=0.8,
        metadata={"help": "Epsilon value for PFSP matchmaking in the league"},
    )
    main_agent_snapshot_frequency: int = field(
        default=500,
        metadata={"help": "Frequency (in episodes) to take snapshots of the main agent"},
    )

    # ID of the main agent in the league (used for evaluation and checkpointing)
    main_agent_id: int = field(
        default=0,
        metadata={"help": "Agent ID of the main agent in the league"},
    )

    # Main Exploiter settings
    main_exploiter_reset_win_rate_threshold: float = field(
        default=0.7,
        metadata={"help": "Win rate threshold to reset main exploiter"},
    )
    main_exploiter_min_games_before_reset: int = field(
        default=100,
        metadata={"help": "Minimum games before resetting main exploiter"},
    )

    # League Exploiter settings
    league_exploiter_snapshot_win_rate_threshold: float = field(
        default=0.7,
        metadata={"help": "Win rate threshold for league exploiter snapshot"},
    )
    league_exploiter_min_games_before_snapshot: int = field(
        default=200,
        metadata={"help": "Minimum games before league exploiter snapshot"},
    )

    # Baseline evaluation settings (Hockey-One-v0)
    eval_episodes: int = field(
        default=50,
        metadata={"help": "Number of evaluation episodes per evaluation call"},
    )
    eval_frequency: int = field(
        default=10000,
        metadata={"help": "Frequency (in steps) to run baseline evaluation"},
    )

    # League toggles
    enable_main_exploiter: bool = field(
        default=False,
        metadata={"help": "Enable the main exploiter"},
    )
    enable_league_exploiter: bool = field(
        default=False,
        metadata={"help": "Enable the league exploiter"},
    )
    disable_snapshots: bool = field(
        default=False,
        metadata={"help": "Disable main agent snapshots"},
    )
    main_avoid_live_exploiters: bool = field(
        default=False,
        metadata={"help": "MAIN_AGENT will never be matched against live exploiters (PPO stability)"},
    )
    main_live_exploiter_pct: float = field(
        default=0.0,
        metadata={"help": "Probability that MAIN plays against the live main_exploiter"},
    )
    main_exploiter_snapshot_on_reset: bool = field(
        default=False,
        metadata={"help": "Take a snapshot of MAIN_EXPLOITER right before it resets to main weights"},
    )
    timesteps_main_only: bool = field(
        default=False,
        metadata={"help": "Training stops when MAIN_AGENT reaches --timesteps (instead of counting all workers)"},
    )

    main_baseline_mix: bool = field(
        default=False,
        metadata={"help": "MAIN_AGENT samples weak/strong baselines with fixed probabilities"},
    )
    main_baseline_weak_pct: float = field(
        default=0.25,
        metadata={"help": "Probability that MAIN_AGENT plays vs WEAK baseline (only if --main_baseline_mix)"},
    )
    main_baseline_strong_pct: float = field(
        default=0.15,
        metadata={"help": "Probability that MAIN_AGENT plays vs STRONG baseline (only if --main_baseline_mix)"},
    )

    main_bandpass_sampling: bool = field(
        default=False,
        metadata={"help": "MAIN samples opponents mainly in a winrate band [low, high], peaked at 0.5"},
    )
    main_bandpass_low: float = field(
        default=0.30,
        metadata={"help": "Lower bound of bandpass winrate sampling"},
    )
    main_bandpass_high: float = field(
        default=0.70,
        metadata={"help": "Upper bound of bandpass winrate sampling"},
    )
    main_bandpass_alpha: float = field(
        default=2.0,
        metadata={"help": "Alpha parameter for bandpass sampling distribution"},
    )
