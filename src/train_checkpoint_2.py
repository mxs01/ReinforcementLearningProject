"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging

from hockey.hockey_env import gym
from agents import init_agent
from replay_buffer import init_replay_buffer
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, PROJECT_NAME, EVALUATION_SEEDS
from utils.custom_parser import TrainingCLIParser, TrainingConfig
from utils.logger import setup_logger
import wandb
import os
import torch.multiprocessing as mp

from opponents.utils import load_opponent_model

from utils.train_utils import train

from eval_checkpoint_2 import main as eval_main

from agents.A_TD3 import ATD3Agent
from agents.TD3 import TD3Agent


def train_worker(rank: int, config: TrainingConfig, global_network: TD3Agent, state_shape: tuple, action_dim: tuple, eval_env: gym.Env = None) -> None:
    """Instatiate training for each worker."""
    rank_0_worker = rank == 0

    if rank_0_worker and ENABLE_WANDB_LOGGING:  # only worker 0 logs
        wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, config=vars(config), job_type="training", reinit=True, settings=wandb.Settings(init_timeout=120))
        logging.info(f"Rank 0: WandB initialized with run-id {wandb.run.id}")
        wandb.define_metric("train/reward", summary="max")
        wandb.define_metric("eval/mean_reward", summary="max")
        wandb.define_metric("eval/win_rate", summary="max")
        wandb.define_metric("train/loss", summary="min")
    else:
        os.environ["WANDB_MODE"] = "disabled"  # disable logging for other workers

    # Separate instance of the training env for each worker
    train_env = load_opponent_model(model_filename=config.opponent_model_filename, apply_custom_opponent=config.apply_custom_opponent)

    agent = ATD3Agent(
        agent_config=config.agent,
        state_dim=state_shape,
        action_dim=(action_dim,),
        train_env=train_env,
        eval_env=eval_env,
        global_network=global_network,
        logging_enabled=rank_0_worker,
    )
    replay_buffer = init_replay_buffer(config.replay_buffer, state_dim=state_shape, action_dim=action_dim)

    train(train_env=train_env, replay_buffer=replay_buffer, agent=agent, config=config, logging_enabled=rank_0_worker)
    if rank_0_worker and ENABLE_WANDB_LOGGING:
        wandb.finish()


def main() -> None:
    """Entry point for training RL Agent"""
    config = TrainingCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)

    for key, value in vars(config).items():
        logging.info(f"{key:<15}: {value!s:>10}")

    # Setup the Hockey environment
    train_env = load_opponent_model(model_filename=config.opponent_model_filename, apply_custom_opponent=config.apply_custom_opponent)
    eval_env = load_opponent_model(model_filename=config.opponent_model_filename, apply_custom_opponent=config.apply_custom_opponent)
    state_shape = train_env.observation_space.shape

    # continous action space
    if isinstance(train_env.action_space, gym.spaces.Box):
        action_dim = train_env.action_space.shape[0]
    # discrete action space
    else:
        action_dim = train_env.action_space.n

    logging.info(f"State space shape: {state_shape} | Action space dimension: {action_dim}")

    if config.agent.agent_mode == "A_TD3":
        logging.info(f"Starting A-TD3 with {config.num_workers} workers.")

        train_env.close()
        global_network = init_agent(config.agent, state_shape, (action_dim,), None, None)

        for netw in global_network.networks.values():
            netw.share_memory()  # shared global network

        # create local workers
        mp.set_start_method("spawn", force=True)
        processes = []
        for rank in range(config.num_workers):
            eval_env_workers = None
            if rank == 0:  # only use worker 0 for evaluation and logging
                eval_env_workers = load_opponent_model(config.opponent_model_filename, apply_custom_opponent=config.apply_custom_opponent)
            process = mp.Process(target=train_worker, args=(rank, config, global_network, state_shape, action_dim, eval_env_workers))
            process.start()
            processes.append(process)

        for process in processes:
            process.join()

        # global network for final evaluation
        eval_env = load_opponent_model(model_filename=config.opponent_model_filename, apply_custom_opponent=config.apply_custom_opponent)
        global_network._eval_env = eval_env
        trained_agent = global_network

    else:
        wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING, config=vars(config), job_type="training")
        wandb.define_metric("train/reward", summary="max")
        wandb.define_metric("eval/mean_reward", summary="max")
        wandb.define_metric("eval/win_rate", summary="max")
        wandb.define_metric("train/loss", summary="min")
        logging.info("Initializing agents")
        agent = init_agent(agent_config=config.agent, train_env=train_env, eval_env=eval_env, state_dim=state_shape, action_dim=(action_dim,))

        logging.info("Initialized agents.")

        logging.info(f"Initializing replay buffer: {config.replay_buffer.buffer_name}")
        replay_buffer = init_replay_buffer(config.replay_buffer, state_dim=state_shape, action_dim=action_dim)
        logging.info(f"Replay buffer initialized: {replay_buffer}")

        trained_agent = train(train_env=train_env, replay_buffer=replay_buffer, agent=agent, config=config, logging_enabled=True)

    logging.info("Training completed. Start final excessive evaluation.")

    logging.info(f"Amount of evaluation seeds {len(EVALUATION_SEEDS)}")

    with wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, job_type="evaluation", config=vars(config)):
        eval_main(prefix="test", agent=trained_agent)


if __name__ == "__main__":
    wandb.login(key=os.environ["WANDB_API_KEY"])
    # with wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING):
    main()
