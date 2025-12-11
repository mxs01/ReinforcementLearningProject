"""
@fileoverview: Custom Argument Parser for Training and Evaluation to ensure DRY principles.
"""

from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from typing import Any, Optional

from utils.constants import AVAILABLE_AGENTS, AVAILABLE_LOG_LEVELS, AVAILABLE_REPLAY_BUFFERS


@dataclass
class BaseConfig:
    action_space_path: str
    no_display: bool
    log_level: str
    file_logging: bool


@dataclass
class ReplayBufferConfig:
    buffer_name: str
    buffer_size: int
    kwargs: Optional[dict[str, Any]] = None


@dataclass
class AgentConfig:
    agent_mode: str


@dataclass
class TrainingConfig(BaseConfig):
    agent: AgentConfig
    replay_buffer: ReplayBufferConfig
    batch_size: int
    learning_rate: float
    gamma: float
    optimize: bool
    n_trials: int
    warmup_steps: int
    timesteps: int
    train_frequency: int
    update_frequency: int
    agent_name: str


@dataclass
class EvalConfig(BaseConfig):
    path_to_model: str


class BaseCLIParser(ArgumentParser, ABC):
    def __init__(self, description: str):
        super().__init__(description=description)
        self.add_argument("--action_space_path", type=str,
                          required=False, help="Path to the action space file.")
        self.add_argument(
            "--no_display", action="store_true", default=False, help="Flag to disable environment rendering during evaluation."
        )
        # logging arguments
        self.add_argument("--log_level", type=str, choices=AVAILABLE_LOG_LEVELS,
                          default="INFO", help="Logging level as string.")
        # the file logging configuration can be found in constants.py
        self.add_argument("--file_logging", action="store_true", default=False,
                          help="Enable logging to a file. Defaults to False")

    @abstractmethod
    def parse_to_dataclass(self) -> Namespace:
        raise NotImplementedError(
            "This method should be implemented in subclasses.")


class TrainingCLIParser(BaseCLIParser):
    def __init__(self):
        super().__init__(description="Argument Parser for the training script.")
        # Add training specific arguments here
        # e.g. self.add_argument('--agent_mode', type=str, choices=AVAILABLE_AGENTS, required=False, help='Mode of the agent.')
        # Add other training specific arguments as needed
        # model specific arguments
        self.add_argument("--agent_mode", type=str, choices=AVAILABLE_AGENTS, default="SAC",
                          required=False, help="Mode of the agent.")
        self.add_argument(
            "--replay_buffer",
            type=str,
            choices=AVAILABLE_REPLAY_BUFFERS,
            required=False,
            default="STANDARD",
            help="Type of replay buffer to use.",
        )

        # hyperparameters
        self.add_argument("--batch_size", type=int, default=128,
                          help="Batch size for training.")
        self.add_argument("--learning_rate", type=float,
                          default=1e-3, help="Learning rate for the optimizer.")
        self.add_argument("--gamma", type=float, default=0.99,
                          help="Discount factor for future rewards.")
        self.add_argument("--buffer_size", type=int,
                          default=1000000, help="Replay buffer size.")

        self.add_argument("--warmup_steps", type=int, default=2000,
                          help="Number of warmup steps before training starts.")

        self.add_argument("--timesteps", type=int, default=100000,
                          help="Total number of training timesteps.")

        self.add_argument("--train_frequency", type=int, default=1,
                          help="Frequency of training steps.")

        self.add_argument("--update_frequency", type=int, default=1000,
                          help="Frequency of target network updates.")

        self.add_argument("--agent_name", type=str, default="agent",
                          help="Name of the agent for logging purposes.")

        # optimizer arguments
        self.add_argument("--optimize", action="store_true", default=False,
                          help="Flag to enable Optuna optimization during training.")
        self.add_argument("--n_trials", type=int, default=50,
                          help="Number of trials for Optuna optimization.")

    def parse_to_dataclass(self) -> TrainingConfig:
        args = vars(self.parse_args())

        agent_config = AgentConfig(
            agent_mode=args.pop("agent_mode"),
        )

        replay_buffer_config = ReplayBufferConfig(
            buffer_name=args.pop("replay_buffer"),
            buffer_size=args.pop("buffer_size"),
        )

        return TrainingConfig(agent=agent_config, replay_buffer=replay_buffer_config, **args)


class EvalCLIParser(BaseCLIParser):
    def __init__(self):
        super().__init__(description="Argument Parser for the evaluation script.")
        # Add evaluation specific arguments here
        self.add_argument("--path_to_model", type=str,
                          required=True, help="Path to the trained model file.")

    def parse_to_dataclass(self) -> EvalConfig:
        args = vars(self.parse_args())
        return EvalConfig(**args)
