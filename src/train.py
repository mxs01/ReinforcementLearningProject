"""
    @fileoverview: This module contains the training logic and the arguments parser for the training script.
"""

from argparse import ArgumentParser, Namespace
import logging
from dataclasses import dataclass

from utils.constants import AVAILABLE_AGENTS, AVAILABLE_REPLAY_BUFFERS, AVAILABLE_LOG_LEVELS
from utils.logger import setup_logger

@dataclass
class TrainingConfig:
    action_space_path: str
    agent_mode: str
    replay_buffer: str
    batch_size: int
    learning_rate: float
    gamma: float
    buffer_size: int
    optimize: bool
    n_trials: int
    log_level: str
    file_logging: bool


def parse_arguments()->TrainingConfig:
    """Utility Method to parse arguments from the CLI

    Returns:
        TrainingConfig: Dataclass containing all training configurations.
    """
    parser = ArgumentParser(description="Argument Parser for the training script.")

    # Add the necessary arguments
    parser.add_argument('--action_space_path', type=str, required=False, help='Path to the action space file.')
    
    # model specific arguments
    parser.add_argument('--agent_mode', type=str, choices=AVAILABLE_AGENTS, required=False, help='Mode of the agent.')
    parser.add_argument('--replay_buffer', type=str, choices=AVAILABLE_REPLAY_BUFFERS, required=False, default="STANDARD", help='Type of replay buffer to use.')

    # hyperparameters
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training.')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate for the optimizer.')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor for future rewards.')
    parser.add_argument('--buffer_size', type=int, default=1000000, help='Replay buffer size.')
    
    
    # optimizer arguments
    parser.add_argument('--optimize', action='store_true', default=False, help='Flag to enable Optuna optimization during training.')
    parser.add_argument('--n_trials', type=int, default=50, help='Number of trials for Optuna optimization.')


    # logging arguments
    parser.add_argument('--log_level', type=str, choices=AVAILABLE_LOG_LEVELS, default="INFO", help='Logging level as string.')
    # the file logging configuration can be found in constants.py
    parser.add_argument('--file_logging', action='store_true', default=False, help='Enable logging to a file. Defaults to False')


    # parse the args and transform to dict
    args = vars(parser.parse_args())

    return TrainingConfig(**args)

def main():

    config = parse_arguments()

    setup_logger(config.log_level, config.file_logging)

    for key,value in vars(config).items():
        logging.info(f"{key:<15}: {str(value):>10}")

    # load the action space
    

    # initialize the agent based on the config.agent_mode

    # initialize the replay buffer based on config.replay_buffer

    # Setup optuna if config.optimize is True

    # Start the training loop with the provided configurations

    # Return the loss metrics or any other relevant information
    return 0


if __name__ == "__main__":
    main()