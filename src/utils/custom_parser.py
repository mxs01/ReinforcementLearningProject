"""
@fileoverview: Custom Argument Parser for Training and Evaluation to ensure DRY principles.
"""

from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from typing import Any, Optional
import logging
from utils.constants import AVAILABLE_AGENTS, AVAILABLE_ALIASES, ALIASES, AVAILABLE_LOG_LEVELS, AVAILABLE_OPPONENTS, AVAILABLE_REPLAY_BUFFERS
from configs import ReplayBufferConfig, OpponentConfig, TrainingConfig, EvalConfig, AgentConfig, SACAgentConfig


class BaseCLIParser(ArgumentParser, ABC):
    def __init__(self, description: str):
        super().__init__(description=description)
        self.add_argument("--no_display", action="store_true", default=False,
                          help="Flag to disable environment rendering during evaluation.")
        # logging arguments
        self.add_argument("--log_level", type=str, choices=AVAILABLE_LOG_LEVELS,
                          default="INFO", help="Logging level as string.")
        # the file logging configuration can be found in constants.py
        self.add_argument("--file_logging", action="store_true", default=False,
                          help="Enable logging to a file. Defaults to False")

        self.add_argument("--agent_filename", type=str, default="agent",
                          help="Name of the file for logging purposes.")

        # opponent specific arguments
        self.add_argument("--opponent_name", type=str, choices=AVAILABLE_OPPONENTS,
                          default="basic", help="Name of the opponent agent to load.")
        self.add_argument("--weak_opponent", action="store_true",
                          default=False, help="Flag to indicate if the opponent is weak.")
        self.add_argument("--player", type=int, choices=[
                          0, 1], default=None, help="Player number for the agent (0 or 1). If None, assigned randomly.")

    def _create_opponent_config(self, args: dict) -> OpponentConfig:
        opponent_config = OpponentConfig(
            opponent_name=args.pop("opponent_name"),
            weak_opponent=args.pop("weak_opponent"),
            player=args.pop("player"),
        )
        return opponent_config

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

        # hyperparameters
        self.add_argument("--batch_size", type=int, default=128,
                          help="Batch size for training.")
        self.add_argument("--policy_lr", type=float,
                          default=1e-3, help="Learning rate for the policy optimizer.")
        self.add_argument("--critic_lr", type=float,
                          default=1e-3, help="Learning rate for the critic optimizer.")
        self.add_argument("--tau", type=float, default=0.005,
                          help="Polyak averaging factor for target network updates.")
        self.add_argument("--gamma", type=float, default=0.99,
                          help="Discount factor for future rewards.")

        self.add_argument("--warmup_steps", type=int, default=50,
                          help="Number of warmup steps before training starts.")

        self.add_argument("--timesteps", type=int, default=int(1e2),
                          help="Total number of training timesteps.")

        self.add_argument("--train_frequency", type=int,
                          default=1, help="Frequency of training steps.")

        self.add_argument("--update_frequency", type=int, default=1000,
                          help="Frequency of target network updates.")

        self.add_argument("--checkpoint_frequency", type=int, default=90,
                          help="Frequency (in steps) to save model checkpoints.")

        self.add_argument("--action_repeats", type=int, default=1,
                          help="Number of times to repeat each action in the environment.")

        # agent training arguments
        self.add_argument("--agent_mode", type=str, default="SAC",
                          required=False, help="Mode of the agent. (filename without .py)")

        # replay buffer arguments
        self.add_argument(
            "--replay_buffer",
            type=str,
            choices=AVAILABLE_REPLAY_BUFFERS,
            required=False,
            default="STANDARD",
            help="Type of replay buffer to use.",
        )

        self.add_argument("--buffer_size", type=int,
                          default=1000000, help="Replay buffer size.")

        # optimizer arguments
        # TODO: integrate optuna optimization
        self.add_argument("--optimize", action="store_true", default=False,
                          help="Flag to enable Optuna optimization during training.")
        self.add_argument("--n_trials", type=int, default=50,
                          help="Number of trials for Optuna optimization.")

    def parse_to_dataclass(self) -> TrainingConfig:
        args = vars(self.parse_args())

        if "agent_mode" not in args or args["agent_mode"] is None:
            raise ValueError(
                "The 'agent_mode' argument is required for training.")

        agent_mode = args.pop("agent_mode")

        if agent_mode not in AVAILABLE_AGENTS:
            logging.error(
                f"Agent mode '{agent_mode}' is not recognized. Available modes: {list(AVAILABLE_AGENTS)}")
            raise ValueError(
                f"Agent mode '{agent_mode}' is not recognized. Available modes: {list(AVAILABLE_AGENTS)}")

        if agent_mode == "SAC":
            agent_config = SACAgentConfig(
                agent_mode=agent_mode,
                agent_filename=args["agent_filename"],
                policy_lr=args.pop("policy_lr"),
                critic_lr=args.pop("critic_lr"),
                gamma=args.pop("gamma"),
                tau=args.pop("tau"),
            )
        else:
            agent_config = AgentConfig(agent_mode=args.pop("agent_mode"),
                                       agent_filename=args["agent_filename"])

        replay_buffer_config = ReplayBufferConfig(
            buffer_name=args.pop("replay_buffer"),
            buffer_size=args.pop("buffer_size"),
        )

        opponent_config = self._create_opponent_config(args)

        return TrainingConfig(agent=agent_config,
                              replay_buffer=replay_buffer_config,
                              opponent=opponent_config,
                              **args)


class EvalCLIParser(BaseCLIParser):
    def __init__(self):
        super().__init__(description="Argument Parser for the evaluation script.")
        # Add evaluation specific arguments here
        self.add_argument("--run_path", type=str, default="53h32nuu", required=True,
                          help="Run path (copied from W&B) to load the trained agent.")

        self.add_argument("--download_dir", type=str, default="./downloaded_models",
                          help="Directory to download the model artifacts.")

        self.add_argument("--tag", type=str, choices=list(AVAILABLE_ALIASES),
                          default="best", help="Tag of the artifact to download.")

    def parse_to_dataclass(self) -> EvalConfig:
        args = vars(self.parse_args())
        opponent_config = self._create_opponent_config(args)
        return EvalConfig(opponent=opponent_config, **args)
