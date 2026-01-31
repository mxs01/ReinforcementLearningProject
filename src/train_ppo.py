"""@fileoverview: PPO training script for Hockey (Phase A: vs Weak)."""

import logging
import os

import numpy as np
import torch
import random
import wandb

from hockey.hockey_env import gym

from agents import init_agent
from replay_buffer import init_rollout_buffer
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, PROJECT_NAME, TRAINING_SEEDS
from utils.custom_parser import TrainingCLIParser, TrainingConfig
from utils.logger import setup_logger

from utils.constants import EVALUATION_SEEDS


def _logprob_consistency_check(agent, rollout_buffer, step: int, n: int = 256) -> None:
    """
    Recompute logp under CURRENT policy for stored (state, action) and compare to stored logp_old.
    If mismatch is huge, actions/logp storage is inconsistent (e.g., env-scaled actions stored by mistake).
    """
    # RolloutBuffer is expected to expose numpy arrays:
    states = rollout_buffer.states
    actions = rollout_buffer.actions
    logp_old = rollout_buffer.log_probs

    N = states.shape[0]
    if N == 0:
        return

    idx = np.random.permutation(N)[: min(n, N)]

    st = torch.tensor(states[idx], device=agent.device, dtype=torch.float32)
    ac = torch.tensor(actions[idx], device=agent.device, dtype=torch.float32)
    lp_old = torch.tensor(logp_old[idx], device=agent.device, dtype=torch.float32)

    with torch.no_grad():
        out = agent.evaluate_actions(st, ac)
        if len(out) == 4:
            lp_new, _, _, _ = out
        else:
            lp_new, _, _ = out

        diff = (lp_new - lp_old).abs().mean().item()
        max_abs = (lp_new - lp_old).abs().max().item()

    wandb.log({"sanity/logp_absdiff_mean": diff, "sanity/logp_absdiff_max": max_abs}, step=step)
    # logging.info(f"[SANITY] logp consistency: mean_abs_diff={diff:.6e} max_abs_diff={max_abs:.6e}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_ppo_hockey_phase_a(
    train_env: gym.Env,
    agent,
    rollout_buffer,
    config: TrainingConfig,
) -> None:
    logging.info("Starting PPO Hockey training (Phase A vs Weak).")

    # --- print effective config + optimizer lr ---
    try:
        opt_lr = agent.optimizers["policy"].param_groups[0]["lr"]
        logging.info(f"[CFG] effective optimizer lr: {opt_lr}")
    except Exception:
        logging.info("[CFG] could not read optimizer lr (agent.optimizers['policy']).")

    logging.info(
        f"[CFG] clip_eps={getattr(agent, 'clip_eps', None)} "
        f"ppo_epochs={getattr(agent, 'ppo_epochs', None)} "
        f"minibatch_size={getattr(agent, 'minibatch_size', None)} "
        f"target_kl={getattr(agent, 'target_kl', None)}"
    )
    logging.info(
        f"[CFG] buffer rollout_len={getattr(rollout_buffer, 'rollout_len', None)} "
        f"gamma={getattr(rollout_buffer, 'gamma', None)} "
        f"gae_lambda={getattr(rollout_buffer, 'gae_lambda', None)}"
    )

    state, _ = train_env.reset()
    last_obs_for_bootstrap = state

    ep_return = 0.0
    ep_len = 0
    episode_idx = 0

    for step in range(config.timesteps):
        # train-mode: (policy_action, logp)
        action_policy_np, logp_np = agent.select_action(state=state)
        value_np = agent.get_value(state)

        # normalize types: store scalars in buffer (like checkpoint-1)
        action_policy_np = np.asarray(action_policy_np, dtype=np.float32)
        logp = float(np.asarray(logp_np).reshape(-1)[0])
        value = float(np.asarray(value_np).reshape(-1)[0])

        total_reward_for_action = 0.0
        terminated = False
        truncated = False
        next_state = state

        for _ in range(config.action_repeats):
            next_state, reward, terminated, truncated, info = train_env.step(action=action_policy_np)
            total_reward_for_action += float(reward)
            if terminated or truncated:
                break

        # Hockey design choice:
        # - use terminated for GAE boundary (goal, etc.)
        # - but reset env on (terminated OR truncated)
        done_for_gae = bool(terminated)
        reset_env = bool(terminated or truncated)

        last_obs_for_bootstrap = next_state

        # IMPORTANT: store POLICY action (already in env bounds for Hockey) in buffer
        rollout_buffer.add(
            state=state,
            action=action_policy_np,
            reward=float(total_reward_for_action),
            done=done_for_gae,
            log_prob=float(logp),
            value=float(value),
        )

        ep_return += float(total_reward_for_action)
        ep_len += 1
        state = next_state

        if reset_env:
            wandb.log(
                {
                    "train/episode_return": float(ep_return),
                    "train/episode_length": int(ep_len),
                    "train/episode_idx": int(episode_idx),
                },
                step=step,
            )
            episode_idx += 1
            state, _ = train_env.reset()
            ep_return = 0.0
            ep_len = 0

        # Update when rollout is full
        if rollout_buffer.is_full():
            # Bootstrap:
            # - If last transition ended an episode via TERMINATED, last_value=0
            # - Else bootstrap from last obs (includes truncated case -> bootstrap)
            if done_for_gae:
                last_value = 0.0
            else:
                last_value = float(np.asarray(agent.get_value(last_obs_for_bootstrap)).reshape(-1)[0])

            rollout_buffer.compute_returns_and_advantages(last_value=last_value)

            # --- buffer debug summary (optional but super useful) ---
            if hasattr(rollout_buffer, "debug_summary"):
                summ = rollout_buffer.debug_summary()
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
                    step=step,
                )
                # logging.info(f"[SANITY] buffer summary: {summ}")

            # --- logprob consistency (should be ~0 BEFORE updating) ---
            _logprob_consistency_check(agent, rollout_buffer, step=step, n=256)

            # PPO update epochs/minibatches with proper KL early-stop
            for epoch in range(agent.ppo_epochs):
                stop_early = False
                for mb in rollout_buffer.minibatches(agent.minibatch_size):
                    metrics = agent.training_step_rollout(mb, step=step)

                    if agent.target_kl is not None:
                        if metrics.get("approx_kl", 0.0) > 1.5 * float(agent.target_kl):
                            logging.info(
                                f"Early stop PPO update at epoch {epoch} due to KL: "
                                f"{metrics['approx_kl']:.6f} > {1.5 * float(agent.target_kl):.6f}"
                            )
                            stop_early = True
                            break
                if stop_early:
                    break

            rollout_buffer.reset()

        # CHECKPOINTING MUST BE INSIDE THE LOOP
        if step > 0 and (step % config.checkpoint_frequency == 0):
            avg_eval_reward, avg_eval_win_ratio = agent.eval(
                step=step,
                seeds=EVALUATION_SEEDS,
                n_episodes=int(config.eval_episodes),
                log_every=0,
            )

            artifact_name = f"PPO_PhaseA_Weak_seed{config.seed}"

            info = agent.save_checkpoint_local(
                artifact_name=artifact_name,
                step=step,
                avg_eval_reward=avg_eval_reward,
                avg_eval_win_ratio=avg_eval_win_ratio,
                save_dir="checkpoints",
            )

            # optional: also upload to W&B as artifact
            agent.log_checkpoint_to_wandb(
                artifact_name=artifact_name,
                step=step,
                step_path=info["step_path"],
                avg_eval_reward=avg_eval_reward,
                avg_eval_win_ratio=avg_eval_win_ratio,
                is_best=info["is_best"],
            )

            wandb.log(
                {
                    "eval/best_win_ratio_so_far": float(
                        getattr(agent, "_eval_win_ratio", avg_eval_win_ratio)
                    ),
                },
                step=step,
            )


def main(config) -> None:
    setup_logger(config.log_level, config.file_logging)

    set_seed(config.seed)
    logging.info(f"[SEED] Using seed={config.seed}")

    for k, v in vars(config).items():
        logging.info(f"{k:<22}: {v!s:>12}")

    # weak opponent
    train_env = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=True)
    eval_env = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=True)

    train_env.reset(seed=config.seed)
    eval_env.reset(seed=config.seed + 12345)

    train_env.action_space.seed(config.seed)
    eval_env.action_space.seed(config.seed + 12345)

    obs_shape = train_env.observation_space.shape
    act_dim = train_env.action_space.shape[0]

    logging.info(f"Obs shape: {obs_shape} | Act dim: {act_dim}")
    logging.info(f"Env action_space.low/high: {train_env.action_space.low} / {train_env.action_space.high}")

    agent = init_agent(
        agent_config=config.agent,
        train_env=train_env,
        eval_env=eval_env,
        state_dim=obs_shape,
        action_dim=(act_dim,),
    )

    assert config.rollout_buffer is not None, "PPO requires rollout buffer."
    rollout_buffer = init_rollout_buffer(
        config=config.rollout_buffer,
        obs_shape=obs_shape,
        act_dim=act_dim,
        device=agent.device,
    )

    train_ppo_hockey_phase_a(
        train_env=train_env,
        agent=agent,
        rollout_buffer=rollout_buffer,
        config=config,
    )


if __name__ == "__main__":
    if "WANDB_API_KEY" in os.environ:
        try:
            wandb.login(key=os.environ["WANDB_API_KEY"])
        except Exception:
            pass

    config = TrainingCLIParser().parse_to_dataclass()

    run_group = getattr(config, "wandb_group", None) or "PPO_PhaseA_Weak"
    name_prefix = getattr(config, "wandb_name_prefix", None) or "PPO_PhaseA_Weak"
    run_name = f"{name_prefix}_seed{config.seed}"

    with wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        mode=ENABLE_WANDB_LOGGING,
        group=run_group,
        name=run_name,
        tags=["ppo", "phaseA", "weak"],
        config=vars(config),
    ):
        main(config)
