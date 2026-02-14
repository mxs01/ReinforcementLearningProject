"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging

from hockey.hockey_env import gym
from agents import init_agent
from replay_buffer import init_replay_buffer
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, PROJECT_NAME, EVALUATION_SEEDS
from utils.custom_parser import TrainingCLIParser
from utils.logger import setup_logger
import wandb
import os
import torch.multiprocessing as mp

from opponents.utils import load_opponent_model

from utils.train_utils import train

from eval_checkpoint_2 import main as eval_main

from agents.A_TD3 import TD3Agent, ATD3Agent

def worker_fn(rank, config, global_agent, state_shape, action_dim, run_id, eval_env=None):
    """Execution loop for an individual A-TD3 worker."""
    is_master_worker = (rank == 0)
    
    if is_master_worker and ENABLE_WANDB_LOGGING:
        # Only the master worker initializes wandb
        wandb.init(
            project=PROJECT_NAME,
            entity=ENTITY_NAME,
            config=vars(config),
            job_type="training",
            reinit=True,
            settings=wandb.Settings(init_timeout=120)
        )
        logging.info(f"Rank 0: WandB initialized. Run ID: {wandb.run.id}")
    else:
        # All other workers are strictly offline
        os.environ["WANDB_MODE"] = "disabled"
   
    # 2. Setup local environment for this worker
    train_env = load_opponent_model(
        model_filename=config.opponent_model_filename, 
        apply_custom_opponent=config.apply_custom_opponent
    )
    
    # 3. Initialize the LOCAL ATD3 Agent
    # Note: We pass the global_agent reference here
    agent = ATD3Agent(
        agent_config=config.agent, 
        state_dim=state_shape, 
        action_dim=(action_dim,), 
        train_env=train_env, 
        eval_env=eval_env,
        global_agent=global_agent,
        logging_enabled=is_master_worker
    )

    # 4. Each worker needs its own local Replay Buffer
    replay_buffer = init_replay_buffer(config.replay_buffer, state_dim=state_shape, action_dim=action_dim)

    # 5. Start training loop (the one we discussed earlier)
    train(
        train_env=train_env,
        replay_buffer=replay_buffer,
        agent=agent,
        config=config,
        logging_enabled=is_master_worker
    )
    if is_master_worker and ENABLE_WANDB_LOGGING:
        wandb.finish()


def main() -> None:
    """Entry point for training RL Agent"""
    # run_id = wandb.run.id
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
    # load the action space
    
    if config.agent.agent_mode == "A_TD3":
        logging.info(f"Starting A-TD3 with {config.num_workers} workers.")
        
        train_env.close()
        
        # 1. Initialize Global Agent
        global_agent = init_agent(config.agent, state_shape, (action_dim,), None, None)
        
        # 2. Move Global Networks to Shared Memory
        for net in global_agent.networks.values():
            net.share_memory()
            
        # 3. Spawn Workers
        mp.set_start_method('spawn', force=True)
        processes = []
        for rank in range(config.num_workers):
            # Rank 0 gets an eval_env, others get None
            eval_env_param = None
            if rank == 0:
                eval_env_param = load_opponent_model(config.opponent_model_filename, apply_custom_opponent=config.apply_custom_opponent)

            p = mp.Process(
                target=worker_fn, 
                args=(rank, config, global_agent, state_shape, action_dim, None, eval_env_param)
            )
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
            
        eval_env = load_opponent_model(
            model_filename=config.opponent_model_filename, 
            apply_custom_opponent=config.apply_custom_opponent
        )
        global_agent._eval_env = eval_env
        trained_agent = global_agent


    # --- STANDARD TD3 CASE ---
    else:

        logging.info("Initializing agents")
        agent = init_agent(agent_config=config.agent, train_env=train_env, eval_env=eval_env, state_dim=state_shape, action_dim=(action_dim,))

        logging.info("Initialized agents.")
        # initialize the replay buffer based on config.replay_buffer

        logging.info(f"Initializing replay buffer: {config.replay_buffer.buffer_name}")
        replay_buffer = init_replay_buffer(config.replay_buffer, state_dim=state_shape, action_dim=action_dim)
        logging.info(f"Replay buffer initialized: {replay_buffer}")

        # # Start the training loop with the provided configurations
        # raise NotImplementedError("Training loop is not implemented yet.")

        trained_agent = train(
            train_env=train_env,
            replay_buffer=replay_buffer,
            agent=agent,
            config=config,
        )

    logging.info("Training completed. Start final excessive evaluation.")

    logging.info(f"Amount of evaluation seeds {len(EVALUATION_SEEDS)}")

    if ENABLE_WANDB_LOGGING:
        with wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, job_type="evaluation", config=vars(config)):
            logging.info("Starting final excessive evaluation.")
            eval_main(prefix="test", agent=trained_agent)
    else:
        eval_main(prefix="test", agent=trained_agent)
    # eval_main(prefix="test", agent=trained_agent)


if __name__ == "__main__":
    wandb.login(key=os.environ["WANDB_API_KEY"])
    # with wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING):
    main()
