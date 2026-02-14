from hockey.hockey_env import gym
from agents import AbstractAgent
from agents.TD3_BC_PPO_LOSS import TD3_BC_PPO_LOSSAgent
from agents.PL_TD3 import PL_TD3Agent
from replay_buffer.base import AbstractReplayBuffer
from utils.constants import TRAINING_SEEDS
from configs import TrainingConfig
import logging


def train(
    train_env: gym.Env,
    replay_buffer: AbstractReplayBuffer,
    agent: AbstractAgent,
    config: TrainingConfig,
    logging_enabled: bool = True
) -> AbstractAgent:
    logging.info("Starting training loop...")

    # reset the environment to get the initial state
    state, _ = train_env.reset()
    if isinstance(agent, PL_TD3Agent):
        agent.reset_hidden_states()
        agent.ou_noise.reset()
        agent.actor_hidden = None

    rewards = [0.0]
    
    if isinstance(agent, TD3_BC_PPO_LOSSAgent):
        logging.info("TD3_BC_PPO_LOSS Agent selected.")
    
        logging.info("Collecting initial warmup steps.")
        for step in range(config.warmup_steps):
            action = train_env.action_space.sample()
            next_state, reward, terminated, truncated, info = train_env.step(action=action)
            replay_buffer.add_experience(state=state, action=action.flatten(), reward=reward, next_state=next_state, done=terminated or truncated, log_prob=0.0)
            state = next_state if not (terminated or truncated) else train_env.reset()[0]
            
            
        logging.info("Starting BC Pre-training.")
        for step in range(config.bc_pretrain_steps):
            if config.replay_buffer.buffer_name == "PRIORITIZED_LOGS":
                batch, idxs, weights = replay_buffer.sample_batch(batch_size=config.batch_size)
            elif config.replay_buffer.buffer_name == "PRIORITIZED":
                raise ValueError("You must choose PRIORITIZED_LOGS buffer for the TD3_BC_PPO_LOSS agent.")
            else:
                batch = replay_buffer.sample_batch(batch_size=config.batch_size)
            agent.bc_only_update(batch)

        logging.info("Starting PPO Training.")
        for step in range(config.timesteps):
            action, log_prob = agent.select_action(state=state)
            action = action.flatten()
            log_prob = log_prob.flatten()[0]
            total_reward_for_action = 0.0
            for _ in range(config.action_repeats):
                next_state, reward, terminated, truncated, info = train_env.step(action=action)
                total_reward_for_action += reward
                done = terminated or truncated
                if done:
                    break

            replay_buffer.add_experience(state=state, action=action, reward=total_reward_for_action, next_state=next_state, done=done, log_prob=log_prob)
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
                if config.replay_buffer.buffer_name == "PRIORITIZED_LOGS":
                    batch, idxs, weights = replay_buffer.sample_batch(batch_size=config.batch_size)
                    # train the policy network
                    loss, td_errors = agent.training_step(batch=batch, step=step, weights=weights)
                    # update priorities
                    replay_buffer.update_priorities(idxs=idxs, td_errors=td_errors)
                elif config.replay_buffer.buffer_name == "PRIORITIZED":
                    raise ValueError("You must choose PRIORITIZED_LOGS buffer for the TD3_BC_PPO_LOSS agent.")
                else:  # assuming STANDARD replay buffer as default
                    batch = replay_buffer.sample_batch(batch_size=config.batch_size)
                    # train the policy network
                    loss, _ = agent.training_step(batch=batch, step=step)
                    
            if step % config.checkpoint_frequency == 0 and step > 0:
                agent.save_checkpoint(artifact_name=config.agent.agent_mode, step=step, seeds=TRAINING_SEEDS)
        
    else:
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
                if isinstance(agent, PL_TD3Agent):
                    agent.reset_hidden_states()
                    agent.actor_hidden = None
                    agent.ou_noise.reset()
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
                elif config.replay_buffer.buffer_name == "PER":
                    s, a, r, ns, d, idxs = replay_buffer.sample_batch(batch_size=config.batch_size)
                    batch = (s, a, r, ns, d)
                    # train the policy network
                    loss, td_errors = agent.training_step(batch=batch, step=step)
                    # update priorities
                    replay_buffer.update_priorities(idxs=idxs, td_errors=td_errors)
                elif config.replay_buffer.buffer_name == "PRIORITIZED_LOGS":
                    raise ValueError("You can choose PRIORITIZED_LOGS buffer only for the TD3_BC_PPO_LOSS agent.")
                else:  # assuming STANDARD replay buffer as default
                    batch = replay_buffer.sample_batch(batch_size=config.batch_size)
                    # train the policy network
                    loss, _ = agent.training_step(batch=batch, step=step)
                    
            if step % config.checkpoint_frequency == 0 and step > 0 and logging_enabled:
                agent.save_checkpoint(artifact_name=config.agent.agent_mode, step=step, seeds=TRAINING_SEEDS)
                
    return agent