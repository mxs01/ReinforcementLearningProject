"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging

from hockey.hockey_env import gym
from agents import AbstractAgent, init_agent
from replay_buffer import init_replay_buffer
from replay_buffer.base import AbstractReplayBuffer
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, PROJECT_NAME, TRAINING_SEEDS
from utils.custom_parser import TrainingCLIParser, TrainingConfig
from utils.logger import setup_logger
import wandb


def train(
    train_env: gym.Env,
    replay_buffer: AbstractReplayBuffer,
    agent: AbstractAgent,
    config: TrainingConfig,
) -> None:
    logging.info("Starting training loop...")

    # reset the environment to get the initial state
    state, _ = train_env.reset()

    rewards = [0.0]
    losses = []

    for step in range(config.timesteps):
        action, _ = agent.select_action(state=state)
        total_reward_for_action = 0.0
        for _ in range(config.action_repeats):
            next_state, reward, terminated, truncated, info = train_env.step(action=action)
            total_reward_for_action += reward
            done = terminated or truncated
            if done:
                break

        replay_buffer.add_experience(state=state, action=action, reward=total_reward_for_action, next_state=next_state, done=done)

        rewards[-1] += total_reward_for_action
        if done:
            state, _ = train_env.reset()
            # open new loss/reward bucket for next episode
            rewards.append(0.0)
            logging.info(f"Episode finished after {step+1} timesteps")
        else:
            state = next_state

        if step > config.warmup_steps and step % config.train_frequency == 0:
            # sample a batch from the replay buffer
            if config.replay_buffer.buffer_name == "PRIORITIZED":
                batch, idxs, weights = replay_buffer.sample_batch(batch_size=config.batch_size)
                # train the policy network
                loss, td_errors = agent.training_step(batch=batch, step=step, weights=weights)
                # update priorities
                replay_buffer.update_priorities(idxs=idxs, td_errors=td_errors)
            else:  # assuming STANDARD replay buffer as default
                batch = replay_buffer.sample_batch(batch_size=config.batch_size)
                # train the policy network
                loss, _ = agent.training_step(batch=batch, step=step)

            # add loss and reward to the current bucket
            losses.append(loss)
            
            if step % config.agent.eval_frequency == 0 and step > 0:
                 agent.eval(step=step, seeds=TRAINING_SEEDS)
                 
                 agent._set_model_to_train()
                 

        if step % config.checkpoint_frequency == 0 and step > 0:
            agent.save_checkpoint(artifact_name=config.agent.agent_mode, step=step, seeds=TRAINING_SEEDS)


def main() -> None:
    """Entry point for training RL Agent"""
    config = TrainingCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)
    # store CLI config as run config without creating a metric
    wandb.config.update(vars(config))

    for key, value in vars(config).items():
        logging.info(f"{key:<15}: {value!s:>10}")

    # Setup the Hockey environment
    train_env = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=False)
    eval_env = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=False)
    state_shape = train_env.observation_space.shape

    # continous action space
    if isinstance(train_env.action_space, gym.spaces.Box):
        action_dim = train_env.action_space.shape[0]
    # discrete action space
    else:
        action_dim = train_env.action_space.n

    logging.info(f"State space shape: {state_shape} | Action space dimension: {action_dim}")
    # load the action space

    logging.info("Initializing agents")
    agent = init_agent(agent_config=config.agent, train_env=train_env, eval_env=eval_env, state_dim=state_shape, action_dim=(action_dim,))

    logging.info("Initialized agents.")
    # initialize the replay buffer based on config.replay_buffer

    logging.info(f"Initializing replay buffer: {config.replay_buffer.buffer_name}")
    replay_buffer = init_replay_buffer(config.replay_buffer)
    logging.info(f"Replay buffer initialized: {replay_buffer}")

    # # Start the training loop with the provided configurations
    # raise NotImplementedError("Training loop is not implemented yet.")

    train(
        train_env=train_env,
        replay_buffer=replay_buffer,
        agent=agent,
        config=config,
    )


if __name__ == "__main__":
    with wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING):
        main()
