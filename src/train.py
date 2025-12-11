"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging
import wandb
from utils.custom_parser import TrainingCLIParser
from utils.logger import setup_logger
from replay_buffer.abstract import AbstractReplayBuffer
import torch.nn as nn
import torch
import tempfile
import os
from utils.constants import ARTIFACT_NAME
from agents import init_agent
from replay_buffer import init_replay_buffer


def train(replay_buffer: AbstractReplayBuffer, agent: nn.Module) -> None:
    pass


def log_model_as_artifact(agent: nn.Module, artifact_name: str) -> None:
    """Log the trained model as an artifact in W&B

    Args:
        agent (nn.Module): RL Model
        artifact_name (str): Name of the model artifact
    """
    try:
        logging.info("Logging the trained model as a W&B artifact...")
        with tempfile.TemporaryDirectory() as tmpdir:
            model_name = f"{artifact_name}.pth"
            out_file = os.path.join(tmpdir, model_name)
            torch.save(agent.state_dict(), out_file)
            artifact = wandb.Artifact(
                name=artifact_name,
                type="model",
                description="Trained RL Agent Model",
            )
            artifact.add_file(out_file, name=model_name)
            wandb.log_artifact(artifact)
    except Exception as e:
        logging.error(f"Failed to log the model artifact: {e}")


def main() -> None:
    config = TrainingCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)
    # store CLI config as run config without creating a metric
    wandb.config.update(vars(config))

    for key, value in vars(config).items():
        logging.info(f"{key:<15}: {value!s:>10}")

    # load the action space

    # initialize the agent based on the config.agent_mode
    agent = init_agent(config.agent_mode, state_dim=(...), action_dim=(...))

    # initialize the replay buffer based on config.replay_buffer
    replay_buffer = init_replay_buffer(replay_buffer_mode=config.replay_buffer.buffer_name,
                                       buffer_size=config.replay_buffer.buffer_size,
                                       kwargs=config.replay_buffer.kwargs or {})

    # Setup optuna if config.optimize is True

    # Initialize the optimizer
    optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate)

    # Start the training loop with the provided configurations
    agent = train(replay_buffer, agent)
    log_model_as_artifact(agent, artifact_name=ARTIFACT_NAME)

    # Return the loss metrics or any other relevant information
    return 0


if __name__ == "__main__":
    with wandb.init(project="HockeyRLAgent", entity="reinforcement_learningws25", mode="disabled"):
        main()
