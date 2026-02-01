"""@fileoverview: PPO training sanity script on Pendulum-v1 (Checkpoint 1)."""

import logging
import os

import gymnasium as gym
import numpy as np
import torch
import wandb

from agents import init_agent
from replay_buffer import init_rollout_buffer
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, CHECKPOINT1_NAME
from utils.custom_parser import TrainingCLIParser
from utils.logger import setup_logger


def _scale_policy_action_to_env(action_policy: np.ndarray, env: gym.Env) -> np.ndarray:
    """
    Policy outputs actions in [-1,1] (tanh-squash).
    Pendulum expects actions in [-2,2].
    Scale explicitly to keep rollout buffer actions in [-1,1] for correct atanh().
    """
    action_policy = np.asarray(action_policy, dtype=np.float32).reshape(-1)
    high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)

    action_env = np.clip(action_policy, -1.0, 1.0) * high
    action_env = np.clip(action_env, low, high)
    return action_env


def eval_pendulum(agent, eval_env: gym.Env, n_episodes: int = 5) -> float:
    """Deterministic evaluation on Pendulum (no hockey winner logic)."""
    agent._set_model_to_eval()
    returns = []
    for _ in range(n_episodes):
        s, _ = eval_env.reset()
        ep_ret = 0.0
        while True:
            a_policy = agent.select_action(s)  # eval-mode returns policy action in [-1,1]
            a_env = _scale_policy_action_to_env(a_policy, eval_env)
            s, r, terminated, truncated, _ = eval_env.step(a_env)
            ep_ret += float(r)
            if terminated or truncated:
                break
        returns.append(ep_ret)
    agent._set_model_to_train()
    return float(np.mean(returns))


def _logprob_consistency_check(agent, rollout_buffer, step: int, n: int = 256) -> None:
    """
    Recompute logp under CURRENT policy for stored (state, action) and compare to stored logp_old.
    If mismatch is huge, actions/logp storage is inconsistent.
    """
    states = rollout_buffer.states
    actions = rollout_buffer.actions
    logp_old = rollout_buffer.log_probs

    N = states.shape[0]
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
    logging.info(f"[SANITY] logp consistency: mean_abs_diff={diff:.6e} max_abs_diff={max_abs:.6e}")


def train_ppo(
    train_env: gym.Env,
    eval_env: gym.Env,
    agent,
    rollout_buffer,
    config,
) -> None:
    logging.info("Starting PPO SANITY training loop (Pendulum).")
    logging.info("NOTE: No agent.save_checkpoint() here to avoid hockey-eval on Pendulum.")
    logging.info("NOTE: Actions are scaled explicitly (policy [-1,1] -> env bounds).")

    # --- print effective config + optimizer lr ---
    opt_lr = agent.optimizers["policy"].param_groups[0]["lr"]
    logging.info(f"[CFG] effective optimizer lr: {opt_lr}")
    logging.info(
        f"[CFG] clip_eps={agent.clip_eps} ppo_epochs={agent.ppo_epochs} minibatch_size={agent.minibatch_size} target_kl={agent.target_kl}"
    )
    logging.info(
        f"[CFG] buffer rollout_len={rollout_buffer.rollout_len} gamma={rollout_buffer.gamma} gae_lambda={rollout_buffer.gae_lambda}"
    )

    # Reward scaling ONLY for Pendulum sanity (keeps critic/adv scales reasonable)
    reward_scale = float(getattr(config, "reward_scale", 0.1))
    logging.info(f"[CFG] Pendulum sanity reward_scale={reward_scale}")

    state, _ = train_env.reset()
    last_obs_for_bootstrap = state  # will be overwritten by last real next_state

    ep_return = 0.0
    ep_len = 0
    episode_idx = 0

    wandb.log({"sanity/eval_return": eval_pendulum(agent, eval_env, n_episodes=5)}, step=0)

    for step in range(config.timesteps):
        # train-mode: (policy_action, logp)
        action_policy_np, logp_np = agent.select_action(state)
        value_np = agent.get_value(state)

        logp = float(np.asarray(logp_np).reshape(-1)[0])
        value = float(np.asarray(value_np).reshape(-1)[0])

        # env action scaling
        action_env_np = _scale_policy_action_to_env(action_policy_np, train_env)

        total_reward_for_action = 0.0
        terminated = False
        truncated = False
        next_state = state

        for _ in range(config.action_repeats):
            next_state, reward, terminated, truncated, _ = train_env.step(action_env_np)

            # --- Pendulum sanity only: reward scaling for numeric stability ---
            reward = float(reward) * reward_scale

            total_reward_for_action += float(reward)
            if terminated or truncated:
                break

        # ------------------------------------------------------------
        # CRITICAL FIX:
        # Pendulum episodes end via TimeLimit -> truncated=True.
        # Therefore: treat (terminated OR truncated) as done for GAE boundary.
        # ------------------------------------------------------------
        done_for_gae = bool(terminated or truncated)
        reset_env = bool(terminated or truncated)

        # Keep the last real next_state for potential bootstrapping
        last_obs_for_bootstrap = next_state

        # IMPORTANT: store POLICY action ([-1,1]) in buffer, not env-scaled action!
        rollout_buffer.add(
            state=state,
            action=action_policy_np,
            reward=total_reward_for_action,
            done=done_for_gae,
            log_prob=logp,
            value=value,
        )

        ep_return += total_reward_for_action
        ep_len += 1

        state = next_state
        if reset_env:
            wandb.log(
                {
                    "sanity/episode_return": float(ep_return),
                    "sanity/episode_length": int(ep_len),
                    "sanity/episode_idx": int(episode_idx),
                },
                step=step,
            )
            episode_idx += 1
            state, _ = train_env.reset()
            ep_return = 0.0
            ep_len = 0

        # rollout full -> compute returns/adv -> PPO update
        if rollout_buffer.is_full():
            # Bootstrap:
            # - If last transition ended an episode (terminated OR truncated), last_value=0
            # - Else bootstrapping from last_obs_for_bootstrap
            if done_for_gae:
                last_value = 0.0
            else:
                last_value = float(np.asarray(agent.get_value(last_obs_for_bootstrap)).reshape(-1)[0])

            rollout_buffer.compute_returns_and_advantages(last_value=last_value)

            # --- buffer debug summary ---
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
            logging.info(f"[SANITY] buffer summary: {summ}")

            # --- logprob consistency (should be ~0 before updating) ---
            _logprob_consistency_check(agent, rollout_buffer, step=step, n=256)

            # PPO update
            for epoch in range(agent.ppo_epochs):
                stop_early = False
                for mb in rollout_buffer.minibatches(agent.minibatch_size):

                    # ---- HARD DEBUG: ensure values_old exists for value clipping ----
                    if step % 20000 == 0:
                        keys = list(mb.keys())
                        logging.info(f"[DBG] minibatch keys: {keys}")
                        if "values_old" in mb:
                            vo = mb["values_old"]
                            try:
                                logging.info(f"[DBG] values_old shape={tuple(vo.shape)} mean={float(torch.as_tensor(vo).float().mean())}")
                            except Exception:
                                logging.info("[DBG] values_old present but could not summarize (non-tensor?)")
                        else:
                            logging.warning("[DBG] values_old MISSING in minibatch -> value clipping OFF")

                    metrics = agent.training_step_rollout(mb, step=step)

                    # ---- REAL PPO early stop (tight) ----
                    if agent.target_kl is not None:
                        if metrics.get("approx_kl", 0.0) > 1.5 * float(agent.target_kl):
                            logging.info(
                                f"Early stop PPO update at epoch {epoch} due to KL: {metrics['approx_kl']:.6f} > {1.5 * float(agent.target_kl):.6f}"
                            )
                            stop_early = True
                            break
                if stop_early:
                    break

            rollout_buffer.reset()

        # periodic deterministic eval (Pendulum)
        if step > 0 and step % 20000 == 0:
            eval_ret = eval_pendulum(agent, eval_env, n_episodes=5)
            wandb.log({"sanity/eval_return": eval_ret}, step=step)
            logging.info(f"[SANITY EVAL] step={step} eval_return={eval_ret:.2f}")


def main() -> None:
    config = TrainingCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)
    wandb.config.update(vars(config))

    for k, v in vars(config).items():
        logging.info(f"{k:<22}: {v!s:>12}")

    # No RescaleAction wrapper here; we scale explicitly in code.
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

    # PPO requires rollout buffer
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
