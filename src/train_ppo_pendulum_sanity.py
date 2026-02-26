"""
@author: Dominique Mayer
@fileoverview: PPO training sanity script on Pendulum-v1 (Checkpoint 1).
"""

from __future__ import annotations

import logging
import os
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import wandb

from agents import init_agent
from replay_buffer import init_rollout_buffer
from utils.constants import CHECKPOINT1_NAME, ENABLE_WANDB_LOGGING, ENTITY_NAME
from utils.custom_parser import TrainingCLIParser
from utils.logger import setup_logger


# Helper: safe buffer add
def _buffer_add(
    rollout_buffer,
    *,
    state: np.ndarray,
    action: np.ndarray,
    reward: float,
    done_for_gae: bool,
    log_prob: float,
    value: float,
    noise: np.ndarray | None,
    z: np.ndarray | None,
) -> None:
    """Add transition to buffer.
    """
    try:
        rollout_buffer.add(
            state=state,
            action=action,
            reward=reward,
            done=bool(done_for_gae),
            log_prob=float(log_prob),
            value=float(value),
            noise=noise,
            z=z,
        )
    except TypeError:
        rollout_buffer.add(
            state=state,
            action=action,
            reward=reward,
            done=bool(done_for_gae),
            log_prob=float(log_prob),
            value=float(value),
        )


# Deterministic eval
def eval_pendulum(agent, eval_env: gym.Env, n_episodes: int = 5) -> float:
    """Deterministic evaluation on Pendulum (no exploration noise)."""
    agent._set_model_to_eval()

    returns: list[float] = []
    for _ in range(int(n_episodes)):
        s, _ = eval_env.reset()
        agent.reset_exploration()

        ep_ret = 0.0
        while True:
            a_env = agent.select_action(s)
            a_env = np.asarray(a_env, dtype=np.float32).reshape(-1)

            s, r, terminated, truncated, _ = eval_env.step(a_env)
            ep_ret += float(r)

            if terminated or truncated:
                break

        returns.append(ep_ret)

    agent._set_model_to_train()
    return float(np.mean(returns)) if returns else 0.0


# PPO logprob consistency check
def _logprob_consistency_check(agent, rollout_buffer, step: int, n: int = 256) -> None:
    """Recompute logp under current policy for stored rollout items and compare to logp_old for sanity.
    """
    states = getattr(rollout_buffer, "states", None)
    actions = getattr(rollout_buffer, "actions", None)
    logp_old = getattr(rollout_buffer, "log_probs", None)

    if states is None or actions is None or logp_old is None:
        return

    N = int(states.shape[0])
    if N <= 0:
        return

    idx = np.random.permutation(N)[: min(n, N)]
    st = torch.tensor(states[idx], device=agent.device, dtype=torch.float32)
    ac = torch.tensor(actions[idx], device=agent.device, dtype=torch.float32)
    lp_old_t = torch.tensor(logp_old[idx], device=agent.device, dtype=torch.float32).view(-1)

    noise_tensor = None
    noise_arr = getattr(rollout_buffer, "noises", None)
    if noise_arr is not None:
        try:
            noise_tensor = torch.tensor(noise_arr[idx], device=agent.device, dtype=torch.float32)
        except Exception:
            noise_tensor = None

    z_tensor = None
    z_arr = getattr(rollout_buffer, "zs", None)
    if z_arr is not None:
        try:
            z_tensor = torch.tensor(z_arr[idx], device=agent.device, dtype=torch.float32)
        except Exception:
            z_tensor = None

    with torch.no_grad():
        lp_new = agent.evaluate_actions(st, ac, noises=noise_tensor, zs=z_tensor)[0].view(-1)
        diff = (lp_new - lp_old_t).abs()
        mean_abs = float(diff.mean().item())
        max_abs = float(diff.max().item())

    wandb.log({"sanity/logp_absdiff_mean": mean_abs, "sanity/logp_absdiff_max": max_abs}, step=int(step))

# Training loop
def train_ppo(
    train_env: gym.Env,
    eval_env: gym.Env,
    agent,
    rollout_buffer,
    config: Any,
) -> None:
    """PPO sanity training loop for Pendulum-v1.
    """
    logging.info("Starting Pendulum training loop.")
    
    opt_lr = agent.optimizers["policy"].param_groups[0]["lr"]
    # sanity logs because of problems with wrong learning rates in some runs
    logging.info(f"[CFG] effective optimizer lr: {opt_lr}")
    logging.info(
        f"[CFG] clip_eps={agent.clip_eps} ppo_epochs={agent.ppo_epochs} "
        f"minibatch_size={agent.minibatch_size} target_kl={agent.target_kl}"
    )
    logging.info(
        f"[CFG] buffer rollout_len={rollout_buffer.rollout_len} gamma={rollout_buffer.gamma} "
        f"gae_lambda={rollout_buffer.gae_lambda}"
    )

    reward_scale = float(getattr(config, "reward_scale", 0.1))
    logging.info(f"[CFG] Pendulum sanity reward_scale={reward_scale}")

    treat_trunc_as_done_for_gae = False
    logging.info(f"[CFG] treat_trunc_as_done_for_gae={treat_trunc_as_done_for_gae} (bootstrap uses terminated-only)")

    state, _ = train_env.reset()
    agent.reset_exploration()

    ep_return = 0.0
    ep_len = 0
    episode_idx = 0

    last_bootstrap_obs = None
    last_bootstrap_terminated = False

    eval_freq = int(getattr(config, "eval_frequency", 5000))
    eval_episodes = int(getattr(config, "eval_episodes", 100))

    eval_ret = eval_pendulum(agent, eval_env, n_episodes=eval_episodes)
    wandb.log({"eval/avg_reward": float(eval_ret)}, step=0)
    logging.info(f"[EVAL] step=0 eval/avg_reward={eval_ret:.2f} (episodes={eval_episodes}, freq={eval_freq})")

    for step in range(int(config.timesteps)):
        action_env_np, logp_np = agent.select_action(state)
        value_np = agent.get_value(state)

        action_env_np = np.asarray(action_env_np, dtype=np.float32).reshape(-1)
        logp = float(np.asarray(logp_np).reshape(-1)[0])
        value = float(np.asarray(value_np).reshape(-1)[0])

        total_reward = 0.0
        terminated = False
        truncated = False
        next_state = state

        for _ in range(int(getattr(config, "action_repeats", 1))):
            next_state, reward, terminated, truncated, _ = train_env.step(action_env_np)
            reward = float(reward) * reward_scale
            total_reward += reward
            if terminated or truncated:
                break

        terminated_flag = bool(terminated)
        truncated_flag = bool(truncated)

        if treat_trunc_as_done_for_gae:
            done_for_gae = bool(terminated_flag or truncated_flag)
        else:
            done_for_gae = bool(terminated_flag)

        last_bootstrap_obs = next_state
        last_bootstrap_terminated = terminated_flag

        noise = getattr(agent, "last_noise", None)
        z = getattr(agent, "last_z", None)

        _buffer_add(
            rollout_buffer,
            state=state,
            action=action_env_np,
            reward=total_reward,
            done_for_gae=done_for_gae,
            log_prob=logp,
            value=value,
            noise=noise,
            z=z,
        )

        ep_return += total_reward
        ep_len += 1
        state = next_state

        if terminated_flag or truncated_flag:
            wandb.log(
                {
                    "sanity/episode_return_scaled": float(ep_return),
                    "sanity/episode_length": int(ep_len),
                    "sanity/episode_idx": int(episode_idx),
                    "sanity/terminated": float(1.0 if terminated_flag else 0.0),
                    "sanity/truncated": float(1.0 if truncated_flag else 0.0),
                },
                step=int(step),
            )

            episode_idx += 1
            state, _ = train_env.reset()
            agent.reset_exploration()

            ep_return = 0.0
            ep_len = 0

        if rollout_buffer.is_full():
            if last_bootstrap_obs is None or last_bootstrap_terminated:
                last_value = 0.0
            else:
                last_value = float(np.asarray(agent.get_value(last_bootstrap_obs)).reshape(-1)[0])

            rollout_buffer.compute_returns_and_advantages(last_value=last_value)

            noises_arr = getattr(rollout_buffer, "noises", None)
            if noises_arr is not None:
                x = np.asarray(noises_arr, dtype=np.float32)[: rollout_buffer.size(), 0]
                if x.shape[0] >= 3:
                    x0 = x[:-1] - float(x[:-1].mean())
                    x1 = x[1:] - float(x[1:].mean())
                    denom = float(x0.std() * x1.std() + 1e-8)
                    ac1 = float((x0 * x1).mean() / denom)
                    dx = float(np.abs(x[1:] - x[:-1]).mean())

                    wandb.log(
                        {"sanity/noise_autocorr_lag1": ac1, "sanity/noise_absdiff_mean": dx},
                        step=int(step),
                    )
                    # sanity log 
                    logging.info(f"[SANITY] noise lag1_autocorr={ac1:.4f} | absdiff_mean={dx:.6f}")

            if hasattr(rollout_buffer, "debug_summary"):
                summ = rollout_buffer.debug_summary()
                logging.info(f"[SANITY] buffer summary: {summ}")
                wandb.log(
                    {
                        "sanity/buf_actions_mean": summ["actions"]["mean"],
                        "sanity/buf_actions_std": summ["actions"]["std"],
                        "sanity/buf_actions_min": summ["actions"]["min"],
                        "sanity/buf_actions_max": summ["actions"]["max"],
                        "sanity/buf_logp_mean": summ["log_probs"]["mean"],
                        "sanity/buf_logp_std": summ["log_probs"]["std"],
                        "sanity/buf_values_mean": summ["values"]["mean"],
                        "sanity/buf_returns_mean": summ["returns"]["mean"],
                        "sanity/buf_adv_mean": summ["advantages"]["mean"],
                        "sanity/buf_adv_std": summ["advantages"]["std"],
                        "sanity/buf_done_frac": summ["dones_frac"],
                    },
                    step=int(step),
                )

            _logprob_consistency_check(agent, rollout_buffer, step=int(step), n=256)

            last_metrics = {}
            for epoch in range(int(agent.ppo_epochs)):
                stop_early = False
                for mb in rollout_buffer.minibatches(int(agent.minibatch_size)):
                    if step % 20000 == 0:
                        keys = list(mb.keys())
                        logging.info(f"[DBG] minibatch keys: {keys}")

                    last_metrics = agent.training_step_rollout(mb, step=int(step))

                    # check for early stopping based on KL divergence
                    if agent.target_kl is not None and last_metrics.get("approx_kl", 0.0) > 2.0 * float(agent.target_kl):
                        logging.info(
                            f"Early stop PPO update at epoch {epoch} due to KL: "
                            f"{last_metrics['approx_kl']:.6f} > {2.0 * float(agent.target_kl):.6f}"
                        )
                        stop_early = True
                        break
                if stop_early:
                    break

            if last_metrics:
                wandb.log(
                    {
                        "sanity/loss": last_metrics.get("loss", 0.0),
                        "sanity/loss_policy": last_metrics.get("loss_policy", 0.0),
                        "sanity/loss_value": last_metrics.get("loss_value", 0.0),
                        "sanity/loss_entropy": last_metrics.get("loss_entropy", 0.0),
                        "sanity/approx_kl": last_metrics.get("approx_kl", 0.0),
                        "sanity/clip_frac": last_metrics.get("clip_frac", 0.0),
                        "sanity/ratio_mean": last_metrics.get("ratio_mean", 0.0),
                        "sanity/noise_abs_mean": last_metrics.get("noise_abs_mean", 0.0),
                        "sanity/noise_std": last_metrics.get("noise_std", 0.0),
                        "sanity/noise_max": last_metrics.get("noise_max", 0.0),
                    },
                    step=int(step),
                )

            rollout_buffer.reset()

        if eval_freq > 0 and step > 0 and (step % eval_freq == 0):
            eval_ret = eval_pendulum(agent, eval_env, n_episodes=eval_episodes)
            wandb.log({"eval/avg_reward": float(eval_ret)}, step=int(step))
            logging.info(f"[EVAL] step={step} eval/avg_reward={eval_ret:.2f} (episodes={eval_episodes})")


# Main
def main() -> None:
    """Pendulum sanity."""
    config = TrainingCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)

    wandb.config.update(vars(config))
    for k, v in vars(config).items():
        logging.info(f"{k:<22}: {v!s:>12}")

    train_env = gym.make("Pendulum-v1", disable_env_checker=True)
    eval_env = gym.make("Pendulum-v1", disable_env_checker=True)

    obs_shape = train_env.observation_space.shape
    act_dim = train_env.action_space.shape[0] if isinstance(train_env.action_space, gym.spaces.Box) else train_env.action_space.n

    logging.info(f"Obs shape: {obs_shape} | Act dim: {act_dim}")
    logging.info(f"Env action_space.low/high: {train_env.action_space.low} / {train_env.action_space.high}")

    agent = init_agent(
        agent_config=config.agent,
        train_env=train_env,
        eval_env=eval_env,
        state_dim=obs_shape,
        action_dim=(act_dim,),
    )

    assert getattr(config, "rollout_buffer", None) is not None, "PPO requires config.rollout_buffer."
    rollout_buffer = init_rollout_buffer(
        config=config.rollout_buffer,
        obs_shape=obs_shape,
        act_dim=act_dim,
        device=agent.device,
    )

    train_ppo(train_env=train_env, eval_env=eval_env, agent=agent, rollout_buffer=rollout_buffer, config=config)


if __name__ == "__main__":
    wandb.login(key=os.environ["WANDB_API_KEY"])
    with wandb.init(project=CHECKPOINT1_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING, name="PPO-SANITY-PENDULUM"):
        main()