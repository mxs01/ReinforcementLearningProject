"""
@fileoverview Module that contains all dataclass configurations for the training and evaluation.
"""

from dataclasses import dataclass
from .agents import AgentConfig
from .replay_buffer import ReplayBufferConfig, RolloutBufferConfig
from typing import Optional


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
    """

    agent: AgentConfig
    replay_buffer: ReplayBufferConfig
    batch_size: int
    optimize: bool
    n_trials: int
    warmup_steps: int
    timesteps: int
    train_frequency: int
    update_frequency: int
    checkpoint_frequency: int
    action_repeats: int
    seed: int = 0
    eval_episodes: int = 20
    rollout_buffer: RolloutBufferConfig | None = None
    wandb_group: Optional[str] = None
    wandb_name_prefix: Optional[str] = None
    resume_path: Optional[str] = None
    opponent_mode: str = "basic"  # "basic" | "trained" | "curriculum"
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

    # League structure
    opponent_pool_size: int
    initial_elo: float
    k_factor: float
    pfsp_epsilon: float
    main_agent_snapshot_frequency: int

    main_agent_id: int

    # Main Exploiter settings
    main_exploiter_reset_win_rate_threshold: float
    main_exploiter_min_games_before_reset: int

    # League Exploiter settings
    league_exploiter_snapshot_win_rate_threshold: float
    league_exploiter_min_games_before_snapshot: int

    # Baseline evaluation settings (Hockey-One-v0)
    eval_episodes: int
    eval_frequency: int

    # League toggles
    enable_main_exploiter: bool
    enable_league_exploiter: bool
    disable_snapshots: bool
