"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging
import wandb
from utils.custom_parser import TrainingCLIParser, TrainingConfig
from utils.logger import setup_logger
from replay_buffer.base import AbstractReplayBuffer
from agents import AbstractAgent
import torch.nn as nn
import torch
import tempfile
import os
from utils.constants import ARTIFACT_NAME
from agents import init_agent
from replay_buffer import init_replay_buffer
from utils.constants import GYM_ENV
from hockey.hockey_env import gym


def train(replay_buffer: AbstractReplayBuffer, policy_net: AbstractAgent, target_net: AbstractAgent, optimizer: torch.optim.Optimizer, config: TrainingConfig) -> None:
    logging.info("Starting training loop...")

    # Setup the Hockey environment
    env = gym.make(GYM_ENV)

    # reset the environment to get the initial state
    state, _ = env.reset()

    for step in range(config.timesteps):

        for _ in range(env.action_repeats):
            next_state, reward, terminated, truncated, info = env.step(
                action=action)
            done = terminated or truncated
            if done:
                break

        action = policy_net.select_action(state=state)
        # collect experience and store in replay buffer
        next_state, reward, terminated, truncated, info = env.step(
            action=action)
        replay_buffer.add_experience(state=state,
                                     action=action,
                                     reward=reward,
                                     next_state=next_state,
                                     done=done)

        if step > config.warmup_steps and step % config.train_frequency == 0:
            # sample a batch from the replay buffer
            batch = replay_buffer.sample_batch(batch_size=config.batch_size)
            # train the policy network
            policy_net.train(batch)

        if config.update_frequency > 0 and step % config.update_frequency == 0:
            # update the target network
            target_net.load_state_dict(policy_net.state_dict())
            target_net.set_model_to_eval()

        if step % 1000 == 0:
            logging.info(f"Training step: {step}/{config.timesteps}")
            logging.info("Log Checkpoint {step} to .")
            target_net.save_checkpoint(
                artifact_name=config.agent_name, step=step, optimizer_checkpoint=optimizer)


def main() -> None:
    config = TrainingCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)
    # store CLI config as run config without creating a metric
    wandb.config.update(vars(config))

    for key, value in vars(config).items():
        logging.info(f"{key:<15}: {value!s:>10}")

    # load the action space

    # initialize the agent based on the config.agent_mode
    logging.info(f"Initializing agents")
    policy_net = init_agent(config=config.agent,
                            state_dim=(...), action_dim=(...))
    target_net = init_agent(config=config.agent,
                            state_dim=(...), action_dim=(...))

    policy_net.set_model_to_train()
    target_net.set_model_to_eval()

    logging.info(
        f"Initialized agents.")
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
    trained_agent = train(replay_buffer=replay_buffer,
                          policy_net=policy_net,
                          target_net=target_net,
                          optimizer=optimizer,
                          config=config)


if __name__ == "__main__":
    with wandb.init(project="HockeyRLAgent", entity="reinforcement_learningws25", mode="disabled"):
        main()
