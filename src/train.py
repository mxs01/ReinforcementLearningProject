"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging

import gymnasium as gym
import hockey.hockey_env as hockey_env
import torch
from agents import AbstractAgent, init_agent
from replay_buffer import init_replay_buffer
from replay_buffer.base import AbstractReplayBuffer
from utils.custom_parser import TrainingCLIParser, TrainingConfig
from utils.logger import setup_logger
from utils.constants import ENTITY_NAME, PROJECT_NAME, ENABLE_WANDB_LOGGING
import wandb


def train(
    env: gym.Env,
    replay_buffer: AbstractReplayBuffer,
    policy_net: AbstractAgent,
    target_net: AbstractAgent,
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
) -> None:
    logging.info("Starting training loop...")

    # reset the environment to get the initial state
    state, _ = env.reset()

    rewards = [0.0]
    losses = []

    for step in range(config.timesteps):
        action = policy_net.select_action(state=state)
        total_reward_for_action = 0.0
        for _ in range(config.action_repeats):
            next_state, reward, terminated, truncated, info = env.step(
                action=action)
            total_reward_for_action += reward
            done = terminated or truncated
            if done:
                break

        replay_buffer.add_experience(
            state=state, action=action, reward=total_reward_for_action, next_state=next_state, done=done)

        rewards[-1] += total_reward_for_action
        if done:
            state, _ = env.reset()
            # open new loss/reward bucket for next episode
            rewards.append(0.0)
            logging.info(f"Episode finished after {step+1} timesteps")
        else:
            state = next_state

        if step > config.warmup_steps and step % config.train_frequency == 0:
            # sample a batch from the replay buffer
            batch = replay_buffer.sample_batch(batch_size=config.batch_size)
            # train the policy network
            loss = policy_net.train(batch)

            # add loss and reward to the current bucket
            losses.append(loss)

        if config.update_frequency > 0 and step % config.update_frequency == 0:
            # update the target network
            target_net.load_state_dict(policy_net.state_dict())
            target_net.set_model_to_eval()

        if step % config.checkpoint_frequency == 0 and step > 0:
            target_net.save_checkpoint(
                artifact_name=config.agent_name, step=step, optimizer_checkpoint=optimizer)


def main() -> None:
    config = TrainingCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)
    # store CLI config as run config without creating a metric
    wandb.config.update(vars(config))

    for key, value in vars(config).items():
        logging.info(f"{key:<15}: {value!s:>10}")

    # Setup the Hockey environment
    train_env = hockey_env.HockeyEnv()
    eval_env = hockey_env.HockeyEnv()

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

    # initialize the agent based on the config.agent_mode
    device = torch.device(
        "cuda") if torch.cuda.is_available() else torch.device("cpu")
    logging.info(f"Using device: {device}")

    logging.info("Initializing agents")
    policy_net = init_agent(agent_config=config.agent,
                            opponent_config=config.opponent,
                            state_dim=state_shape,
                            action_dim=action_dim,
                            train_env=train_env,
                            eval_env=eval_env)
    target_net = init_agent(agent_config=config.agent,
                            opponent_config=config.opponent,
                            state_dim=state_shape,
                            action_dim=action_dim,
                            train_env=train_env,
                            eval_env=eval_env)

    # move agents to device
    policy_net.to(device)
    target_net.to(device)

    # set training and evaluation modes
    policy_net.set_model_to_train()
    target_net.set_model_to_eval()

    logging.info("Initialized agents.")
    # initialize the replay buffer based on config.replay_buffer

    logging.info(
        f"Initializing replay buffer: {config.replay_buffer.buffer_name}")
    replay_buffer = init_replay_buffer(config.replay_buffer)
    logging.info(f"Replay buffer initialized: {replay_buffer}")

    # Initialize the optimizer
    logging.info("Setting up the optimizer...")
    optimizer = torch.optim.AdamW(
        policy_net.get_parameters(), lr=config.learning_rate)
    logging.info(f"Optimizer set up: {optimizer}")
    # Setup optuna if config.optimize is True

    # # Start the training loop with the provided configurations
    # raise NotImplementedError("Training loop is not implemented yet.")
    # train(replay_buffer=replay_buffer, policy_net=policy_net,
    #       target_net=target_net, optimizer=optimizer, device=device, config=config)


if __name__ == "__main__":
    with wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING):
        main()
