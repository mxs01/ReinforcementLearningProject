"""
@fileoverview Module that contains all dataclass configurations for the training and evaluation.
"""

from dataclasses import dataclass
from typing import Any, Optional
from .agents import AgentConfig
from .replay_buffer import ReplayBufferConfig
from utils.constants import ALIASES, AVAILABLE_OPPONENTS


@dataclass
class OpponentConfig:
    """Configuration for the Opponent of our Agent
    Attributes:
            opponent_name (AVAILABLE_OPPONENTS): Name/type of the opponent.
            weak_opponent (bool): Flag to indicate if the opponent is weak.
            player (Optional[int]): Player number (1 or 2) for our agent.
    """

    opponent_name: AVAILABLE_OPPONENTS
    weak_opponent: bool = False
    player: Optional[int] = None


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


@dataclass
class TrainingConfig(BaseConfig):
    """Configuration dataclass for Training
    Attributes:
            agent (AgentConfig): Configuration for the agent.
            replay_buffer (ReplayBufferConfig): Configuration for the replay buffer.
            opponent (OpponentConfig): Configuration for the opponent agent.
            batch_size (int): Batch size for training.
            policy_lr (float): Learning rate for the policy optimizer.
            critic_lr (float): Learning rate for the critic optimizer.
            gamma (float): Discount factor for future rewards.
            optimize (bool): Flag to enable/disable optimization.
    """

    agent: AgentConfig
    replay_buffer: ReplayBufferConfig
    opponent: OpponentConfig
    batch_size: int
    optimize: bool
    n_trials: int
    warmup_steps: int
    timesteps: int
    train_frequency: int
    update_frequency: int
    checkpoint_frequency: int
    action_repeats: int


@dataclass
class EvalConfig(BaseConfig):
    """Configuration dataclass for Evaluation
    Attributes:
            run_path (str): Path to the training run to evaluate.
            download_dir (str): Directory to download models/artifacts.
            tag (ALIASES): Alias tag for the model version.
            opponent (OpponentConfig): Configuration for the opponent agent.
    """

    run_path: str
    download_dir: str
    tag: ALIASES
    opponent: OpponentConfig
