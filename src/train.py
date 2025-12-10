"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging
import wandb
from utils.custom_parser import TrainingCLIParser
from utils.logger import setup_logger
from replay_buffer.abstract import AbstractReplayBuffer
import torch.nn as nn


def train(replay_buffer: AbstractReplayBuffer, agent: nn.Module) -> None:
    pass


def main() -> None:
    config = TrainingCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)
    # store CLI config as run config without creating a metric
    wandb.config.update(vars(config))

    for key, value in vars(config).items():
        logging.info(f"{key:<15}: {value!s:>10}")

    # load the action space

    # initialize the agent based on the config.agent_mode

    # initialize the replay buffer based on config.replay_buffer

    # Setup optuna if config.optimize is True

    # Start the training loop with the provided configurations

    # Return the loss metrics or any other relevant information
    return 0


if __name__ == "__main__":
    with wandb.init(project="HockeyRLAgent", entity="reinforcement_learningws25"):
        main()
