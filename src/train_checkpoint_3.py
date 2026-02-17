"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging

from hockey.hockey_env import gym
from agents import init_agent
from replay_buffer import init_replay_buffer
from utils.load_checkpoint import load_checkpoint
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, PROJECT_NAME, EVALUATION_SEEDS
from utils.custom_parser import TrainingCLIParser
from utils.logger import setup_logger
import wandb
import os

from opponents.utils import load_opponent_model

from utils.train_utils import train

from eval_checkpoint_2 import main as eval_main


def main() -> None:
    """Entry point for training RL Agent"""
    config = TrainingCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)
    # store CLI config as run config without creating a metric
    wandb.config.update(vars(config))

    for key, value in vars(config).items():
        logging.info(f"{key:<15}: {value!s:>10}")

    # Setup the Hockey environment
    train_env = load_opponent_model(
        model_filename=config.opponent_model_filename, apply_custom_opponent=config.apply_custom_opponent)
    eval_env = load_opponent_model(
        model_filename=config.opponent_model_filename, apply_custom_opponent=config.apply_custom_opponent)
    state_shape = train_env.observation_space.shape

    # continous action space
    if isinstance(train_env.action_space, gym.spaces.Box):
        action_dim = train_env.action_space.shape[0]
    # discrete action space
    else:
        action_dim = train_env.action_space.n

    logging.info(
        f"State space shape: {state_shape} | Action space dimension: {action_dim}")
    # load the action space
    logging.info("Initializing agents")
    if not config.agent.train_from_checkpoint:
        raise ValueError(
            "Cannot load model path when 'train_from_checkpoint' is set to False.")
    if not config.agent.load_model_path:
        raise ValueError(
            "Must provide 'load_model_path' when 'train_from_checkpoint' is set to True.")

    checkpoint = load_checkpoint(
        filepath=config.agent.load_model_path)

    logging.info("Initializing agents")
    agent = init_agent(agent_config=config.agent, train_env=train_env,
                       eval_env=eval_env, state_dim=state_shape, action_dim=(
                           action_dim,),
                       checkpoint=checkpoint)

    logging.info("Initialized agents.")
    # initialize the replay buffer based on config.replay_buffer

    logging.info(
        f"Initializing replay buffer: {config.replay_buffer.buffer_name}")
    replay_buffer = init_replay_buffer(config.replay_buffer)
    logging.info(f"Replay buffer initialized: {replay_buffer}")

    # # Start the training loop with the provided configurations
    # raise NotImplementedError("Training loop is not implemented yet.")

    train(
        train_env=train_env,
        replay_buffer=replay_buffer,
        agent=agent,
        config=config,
        logging_enabled=True
    )

    logging.info("Training completed. Start final excessive evaluation.")

    logging.info(f"Amount of evaluation seeds {len(EVALUATION_SEEDS)}")

    eval_main(prefix="test")


if __name__ == "__main__":
    wandb.login(key=os.environ["WANDB_API_KEY"])
    with wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING):
        main()
