"""
@fileoverview Module that contains all dataclass configurations for the training and evaluation.
"""

from dataclasses import dataclass, field
from .agents import AgentConfig
from .replay_buffer import ReplayBufferConfig, RolloutBufferConfig
from typing import Literal, Optional


@dataclass
class BaseConfig:
    """Base Configuration for both Training and Evaluation
    Attributes:
            agent_filename (str): Name of the file for logging purposes.
            no_display (bool): Flag to disable environment rendering during evaluation.
            log_level (str): Logging level as string.
            file_logging (bool): Enable logging to a file.
    """

    agent_filename: str
    no_display: bool
    log_level: str
    file_logging: bool
    opponent_model_dir: str
    opponent_model_filename: str
    apply_custom_opponent: bool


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

    agent: AgentConfig
    replay_buffer: ReplayBufferConfig
    batch_size: int
    optimize: bool
    n_trials: int
    warmup_steps: int
    timesteps: int
    train_frequency: int
    checkpoint_frequency: int
    action_repeats: int
    num_workers: int
    seed: int = 0
    eval_episodes: int = 20
    rollout_buffer: RolloutBufferConfig | None = None
    wandb_group: Optional[str] = None
    wandb_name_prefix: Optional[str] = None
    resume_path: Optional[str] = None
    opponent_mode: Literal["basic", "trained", "curriculum"] = "basic"
    curriculum: Optional[str] = None
    # self-play options (used when opponent_mode="curriculum" and includes selfplay)
    selfplay_pool: Optional[str] = None  # e.g. "path1,path2,..." or a directory
    selfplay_update_every: int = 200000
    selfplay_max_pool: int = 8


@dataclass
class EvalConfig(BaseConfig):
    """Configuration dataclass for Evaluation
    Attributes:
            run_path (str): Path to the training run to evaluate.
            download_dir (str): Directory to download models/artifacts.
            tag (str): Alias tag for the model version.
    """
    run_path: str
    download_dir: str
    tag: str


@dataclass
class LeagueTrainingConfig(TrainingConfig):
    """Configuration for league-based training with AlphaStar-inspired architecture."""

    # had to add default values

    # League structure
    opponent_pool_size: int = 50
    initial_elo: float = 1000.0
    k_factor: float = 32.0
    pfsp_epsilon: float = 0.8
    main_agent_snapshot_frequency: int = 500

    # id of the main agent in the league (used for evaluation and checkpointing)
    main_agent_id: int = 0

    # Main Exploiter settings
    main_exploiter_reset_win_rate_threshold: float = 0.7
    main_exploiter_min_games_before_reset: int = 100

    # League Exploiter settings
    league_exploiter_snapshot_win_rate_threshold: float = 0.7
    league_exploiter_min_games_before_snapshot: int = 200

    # Baseline evaluation settings (Hockey-One-v0)
    eval_episodes: int = 50
    eval_frequency: int = 10000

    # League toggles
    enable_main_exploiter: bool = False
    enable_league_exploiter: bool = False
    disable_snapshots: bool = False
    main_avoid_live_exploiters: bool = False
    main_live_exploiter_pct: float = 0.0
    main_exploiter_snapshot_on_reset: bool = False
    timesteps_main_only: bool = False

    main_baseline_mix: bool = False
    main_baseline_weak_pct: float = 0.25
    main_baseline_strong_pct: float = 0.15

    main_bandpass_sampling: bool = False
    main_bandpass_low: float = 0.30
    main_bandpass_high: float = 0.70
    main_bandpass_alpha: float = 2.0
