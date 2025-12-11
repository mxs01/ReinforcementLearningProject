"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging
import wandb
from utils.custom_parser import TrainingCLIParser, TrainingConfig
from utils.logger import setup_logger
from replay_buffer.base import AbstractReplayBuffer
import torch.nn as nn
import torch
import tempfile
import os
from utils.constants import ARTIFACT_NAME
from agents import init_agent
from replay_buffer import init_replay_buffer

from hockey.hockey_env import gym


def train(replay_buffer: AbstractReplayBuffer, policy_net: nn.Module, target_net:nn.Module, config:TrainingConfig) -> None:

    logging.info("Starting training loop...")
    
    # Setup the Hockey environment
    env = gym.make("Hockey-One-v0")
    
    # reset the environment to get the initial state
    env.reset()
    
    # state = env.
    
    for step in range(config.timesteps):
        
        if step < config.warmup_steps:
            action = env.action_space.sample()  # take random action during warmup
        # collect experience and store in replay buffer
        state = env.step()
        buffer.add(...)  # Add experience to the buffer
    

        

    
    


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
    logging.info(f"Initializing agent: {config.agent.agent_mode}")
    agent = init_agent(config=config.agent, state_dim=(...), action_dim=(...))
    logging.info(f"Agent initialized: {agent}")
    # initialize the replay buffer based on config.replay_buffer

    logging.info(
        f"Initializing replay buffer: {config.replay_buffer.buffer_name}")
    replay_buffer = init_replay_buffer(config.replay_buffer)
    logging.info(f"Replay buffer initialized: {replay_buffer}")

    # Initialize the optimizer
    logging.info("Setting up the optimizer...")
    optimizer = torch.optim.AdamW(agent.parameters(), lr=config.learning_rate)
    logging.info(f"Optimizer set up: {optimizer}")
    # Setup optuna if config.optimize is True

    # Start the training loop with the provided configurations
    trained_agent = train(replay_buffer, agent)
    log_model_as_artifact(trained_agent, artifact_name=ARTIFACT_NAME)

    # Return the loss metrics or any other relevant information
    return 0


if __name__ == "__main__":
    with wandb.init(project="HockeyRLAgent", entity="reinforcement_learningws25", mode="disabled"):
        main()
