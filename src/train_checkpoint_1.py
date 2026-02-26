"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging
import gymnasium as gym
import torch.multiprocessing as mp
from gymnasium.wrappers import RescaleAction
from agents import init_agent
from agents.A_TD3 import ATD3Agent
from agents.TD3 import TD3Agent
from configs import TrainingConfig
from replay_buffer import init_replay_buffer
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, CHECKPOINT1_NAME, PROJECT_NAME
from utils.custom_parser import TrainingCLIParser
from utils.logger import setup_logger
import wandb
import os
from utils.train_utils import train


def train_worker(rank: int, config: TrainingConfig, global_network: TD3Agent, state_shape: tuple, action_dim: int) -> None:
    """Instantiate training for each worker. Envs are created inside the worker to avoid pickling issues."""
    rank_0_worker = rank == 0

    if rank_0_worker and ENABLE_WANDB_LOGGING:  # only worker 0 logs
        wandb.init(
            project=CHECKPOINT1_NAME,
            entity=ENTITY_NAME,
            config=vars(config),
            mode=ENABLE_WANDB_LOGGING,
            job_type="training",
            reinit=True,
            settings=wandb.Settings(init_timeout=120),
        )
    else:
        os.environ["WANDB_MODE"] = "disabled"

    train_env = gym.make("Pendulum-v1", disable_env_checker=True)
    train_env = RescaleAction(train_env, min_action=-2.0, max_action=2.0)
    eval_env = None
    if rank_0_worker:
        eval_env = gym.make("Pendulum-v1", disable_env_checker=True)
        eval_env = RescaleAction(eval_env, min_action=-2.0, max_action=2.0)

    agent = ATD3Agent(
        agent_config=config.agent,
        state_dim=state_shape,
        action_dim=(action_dim,),
        train_env=train_env,
        eval_env=eval_env,
        global_network=global_network,
        logging_enabled=rank_0_worker,
    )
    replay_buffer = init_replay_buffer(
        config.replay_buffer,
        state_dim=state_shape,
        action_dim=action_dim,
    )
    train(
        train_env=train_env,
        replay_buffer=replay_buffer,
        agent=agent,
        config=config,
        logging_enabled=rank_0_worker,
    )
    if rank_0_worker and ENABLE_WANDB_LOGGING:
        wandb.finish()


def main() -> None:
    """Entry point for training RL Agent"""
    config = TrainingCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)

    for key, value in vars(config).items():
        logging.info(f"{key:<15}: {value!s:>10}")

    # Setup the Pendulum environment
    train_env = gym.make("Pendulum-v1", disable_env_checker=True)
    train_env = RescaleAction(train_env, min_action=-2.0, max_action=2.0)

    eval_env = gym.make("Pendulum-v1", disable_env_checker=True)
    eval_env = RescaleAction(eval_env, min_action=-2.0, max_action=2.0)

    state_shape = train_env.observation_space.shape

    # continous action space
    if isinstance(train_env.action_space, gym.spaces.Box):
        action_dim = train_env.action_space.shape[0]
    else:
        action_dim = train_env.action_space.n

    logging.info(f"State space shape: {state_shape} | Action space dimension: {action_dim}")

    if config.agent.agent_mode == "A_TD3":
        logging.info(f"Starting A-TD3 with {config.num_workers} workers.")

        train_env.close()
        eval_env.close()

        global_network = init_agent(config.agent, state_shape, (action_dim,), None, None)

        for netw in global_network.networks.values():
            netw.share_memory()  # shared global network

        # create local workers
        mp.set_start_method("spawn", force=True)
        processes = []
        for rank in range(config.num_workers):
            process = mp.Process(
                target=train_worker,
                args=(rank, config, global_network, state_shape, action_dim),
            )
            process.start()
            processes.append(process)

        for process in processes:
            process.join()

        # global network for final evaluation
        eval_env = gym.make("Pendulum-v1", disable_env_checker=True)
        eval_env = RescaleAction(eval_env, min_action=-2.0, max_action=2.0)
        global_network._eval_env = eval_env

    else:
        wandb.init(project=CHECKPOINT1_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING, config=vars(config), job_type="training")

        logging.info("Initializing agents")
        agent = init_agent(
            agent_config=config.agent,
            train_env=train_env,
            eval_env=eval_env,
            state_dim=state_shape,
            action_dim=(action_dim,),
        )
        logging.info("Initialized agents.")

        # initialize the replay buffer based on config.replay_buffer
        logging.info(f"Initializing replay buffer: {config.replay_buffer.buffer_name}")
        replay_buffer = init_replay_buffer(config.replay_buffer, state_dim=state_shape, action_dim=action_dim)
        logging.info(f"Replay buffer initialized: {replay_buffer}")

        _ = train(
            train_env=train_env,
            replay_buffer=replay_buffer,
            agent=agent,
            config=config,
            logging_enabled=True,
        )


if __name__ == "__main__":
    with wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING):
        main()
