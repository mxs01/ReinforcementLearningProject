"""
@author: Dominique Mayer
@fileoverview: Training script for Hockey.
Multiple options:
- Curriculum format: "0:weak=1.0;200000:weak=0.8,strong=0.2;600000:strong=0.5,trained=0.5"
- Self-play pool: provide directory with .pth checkpoints.
- Only weak/strong Basic Opponent
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import wandb

import src.opponents.base  # noqa: F401

from hockey.hockey_env import BasicOpponent, gym

from agents import init_agent
from replay_buffer import init_rollout_buffer
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, EVALUATION_SEEDS, PROJECT_NAME
from utils.custom_parser import TrainingCLIParser, TrainingConfig
from utils.logger import setup_logger


# =========================
# Sanity helpers
# =========================
def _logprob_consistency_check(agent, rollout_buffer, step: int, n: int = 256) -> None:
    """Recomputes log-probs from buffer samples and logs absolute diffs to W&B.

    Sanity to detect mismatches between behavior log-probs
    and current evaluate_actions behavior when provided the same (state, z, noise).
    """
    roll = rollout_buffer._to_torch()
    N = roll.states.shape[0]
    if N == 0:
        return

    idx = torch.randperm(N, device=agent.device)[: min(n, N)]
    st = roll.states[idx]
    ac = roll.actions[idx]
    zs = roll.zs[idx]
    lp_old = roll.log_probs_old[idx].view(-1)
    noises = roll.noises[idx]

    with torch.no_grad():
        lp_new, _, _, _ = agent.evaluate_actions(st, ac, noises=noises, zs=zs)
        lp_new = lp_new.view(-1)
        diff = (lp_new - lp_old).abs()

    wandb.log(
        {
            "sanity/logp_absdiff_mean": float(diff.mean().item()),
            "sanity/logp_absdiff_max": float(diff.max().item()),
            "sanity/logp_old_mean": float(lp_old.mean().item()),
            "sanity/logp_new_mean": float(lp_new.mean().item()),
            "sanity/z_abs_mean": float(zs.abs().mean().item()),
            "sanity/noise_abs_mean": float(noises.abs().mean().item()),
            "debug/noise_tensor_is_none": 0.0,
        },
        step=step,
    )


def _online_logprob_check(
    agent,
    state_np: np.ndarray,
    action_np: np.ndarray,
    logp_old: float,
    noise_np,
    z_np,
    step: int,
    tol: float = 1e-3,
) -> None:
    """Recompute log-prob on the same step (state, action, noise, z) and log mismatch.
    """
    if z_np is None:
        wandb.log({"sanity/online_logp_check_skipped_z_none": 1.0}, step=step)
        return

    # tensors [1, ...]
    st = torch.tensor(state_np, device=agent.device, dtype=torch.float32).unsqueeze(0)
    ac = torch.tensor(np.asarray(action_np, np.float32), device=agent.device, dtype=torch.float32).unsqueeze(0)
    zz = torch.tensor(np.asarray(z_np, np.float32), device=agent.device, dtype=torch.float32).unsqueeze(0)

    nn = None
    if noise_np is not None:
        nn = torch.tensor(np.asarray(noise_np, np.float32), device=agent.device, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        lp_new, ent, v, _dbg = agent.evaluate_actions(st, ac, noises=nn, zs=zz)
        lp_new_f = float(lp_new.view(-1)[0].item())
        ent_f = float(ent.view(-1)[0].item())
        v_f = float(v.view(-1)[0].item())

    diff = abs(lp_new_f - float(logp_old))

    wandb.log(
        {
            "sanity/online_logp_absdiff": float(diff),
            "sanity/online_logp_old": float(logp_old),
            "sanity/online_logp_new": float(lp_new_f),
            "sanity/online_entropy": float(ent_f),
            "sanity/online_value": float(v_f),
            "sanity/online_action_min": float(np.min(action_np)),
            "sanity/online_action_max": float(np.max(action_np)),
            "sanity/online_noise_abs_mean": float(np.mean(np.abs(noise_np))) if noise_np is not None else 0.0,
            "sanity/online_z_abs_mean": float(np.mean(np.abs(z_np))) if z_np is not None else 0.0,
        },
        step=step,
    )

    if diff > tol:
        logging.warning(
            f"[ONLINE LOGP MISMATCH] step={step} diff={diff:.4e} "
            f"lp_old={float(logp_old):.6f} lp_new={lp_new_f:.6f}"
        )


# Reproducibility
def set_seed(seed: int) -> None:
    """Set seeds for python, numpy, torch (incl. CUDA) and enforce deterministic cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Evaluation
def eval_vs_basic_opponent(
    eval_env: gym.Env,
    agent,
    seeds: List[int],
    n_episodes: int,
    opponent_weak: bool,
    step: int,
    prefix: str,
    log_every: int = 0,
) -> Tuple[float, float]:
    """Evaluate agent vs BasicOpponent (weak/strong) by swapping eval_env.unwrapped.opponent.

    Returns:
        (avg_reward, win_ratio)
    """
    eval_env.unwrapped.opponent = BasicOpponent(weak=bool(opponent_weak))

    episode_rewards: List[float] = []
    episode_wins: List[int] = []

    agent._set_model_to_eval()  # make select_action deterministic

    try:
        with torch.no_grad():
            for ep in range(int(n_episodes)):
                seed = int(seeds[ep % len(seeds)])
                obs, _info = eval_env.reset(seed=seed)

                total_r = 0.0
                while True:
                    action = agent.select_action(obs)  # deterministic in eval
                    obs, r, terminated, truncated, info = eval_env.step(action)
                    total_r += float(r)

                    if terminated or truncated:
                        winner = int(info.get("winner", -1))
                        episode_rewards.append(total_r)
                        episode_wins.append(winner)
                        break

                if log_every and ((ep + 1) % int(log_every) == 0):
                    logging.info(
                        f"[{prefix}] ep {ep+1}/{n_episodes} wins={episode_wins.count(1)} "
                        f"draws={episode_wins.count(0)} losses={episode_wins.count(-1)} "
                        f"reward={total_r:.2f}"
                    )

        rewards_np = np.array(episode_rewards, np.float32)
        wins_np = np.array(episode_wins, np.int8)

        avg_reward = float(np.mean(rewards_np)) if len(rewards_np) else 0.0
        win_ratio = float(np.sum(wins_np == 1) / len(wins_np)) if len(wins_np) else 0.0
        draw_ratio = float(np.sum(wins_np == 0) / len(wins_np)) if len(wins_np) else 0.0
        loss_ratio = float(np.sum(wins_np == -1) / len(wins_np)) if len(wins_np) else 0.0

        wandb.log(
            {
                f"{prefix}/avg_reward": avg_reward,
                f"{prefix}/win_ratio": win_ratio,
                f"{prefix}/draw_ratio": draw_ratio,
                f"{prefix}/loss_ratio": loss_ratio,
                f"{prefix}/n_episodes": int(n_episodes),
                f"{prefix}/opponent_is_weak": float(1.0 if opponent_weak else 0.0),
            },
            step=step,
        )

        return avg_reward, win_ratio

    finally:
        agent._set_model_to_train()


# =========================
# Curriculum + Opponent Manager
# =========================
@dataclass
class CurriculumStage:
    """Single curriculum stage definition.

    Attributes:
        start_step: Global training step from which this stage becomes active.
        probs: Sampling probabilities per opponent type (normalized per stage).
               Example: {"weak": 0.8, "strong": 0.2}
    """

    start_step: int
    probs: Dict[str, float]


def parse_curriculum(curriculum: Optional[str]) -> List[CurriculumStage]:
    """Parse curriculum string into a sorted list of CurriculumStage.

    Format:
        "0:weak=1.0;200000:weak=0.8,strong=0.2;600000:strong=0.5,trained=0.5"

    Allowed opponent types:
        weak, strong, trained, selfplay

    Notes:
        - Probabilities are normalized per stage.
        - If curriculum is empty/None, defaults to always 'weak'.
        - If the first stage doesn't start at step 0, a default 0:weak=1.0 stage is inserted.
    """
    if curriculum is None or str(curriculum).strip() == "":
        return [CurriculumStage(start_step=0, probs={"weak": 1.0})]

    stages: List[CurriculumStage] = []
    chunks = [c.strip() for c in str(curriculum).split(";") if c.strip()]

    for ch in chunks:
        if ":" not in ch:
            raise ValueError(f"Bad curriculum stage (missing ':'): '{ch}'")

        left, right = ch.split(":", 1)
        start = int(left.strip())

        probs: Dict[str, float] = {}
        parts = [p.strip() for p in right.split(",") if p.strip()]
        for p in parts:
            if "=" not in p:
                raise ValueError(f"Bad curriculum prob (missing '='): '{p}' in '{ch}'")
            k, v = p.split("=", 1)
            probs[k.strip()] = float(v.strip())

        s = sum(max(0.0, x) for x in probs.values())
        if s <= 0:
            raise ValueError(f"Curriculum stage has non-positive probs: '{ch}'")

        probs = {k: max(0.0, v) / s for k, v in probs.items()}
        stages.append(CurriculumStage(start_step=start, probs=probs))

    stages.sort(key=lambda x: x.start_step)

    if stages[0].start_step != 0:
        stages.insert(0, CurriculumStage(start_step=0, probs={"weak": 1.0}))

    return stages


def get_stage_for_step(stages: List[CurriculumStage], step: int) -> CurriculumStage:
    """Return the active curriculum stage for a given global step."""
    current = stages[0]
    for st in stages:
        if st.start_step <= step:
            current = st
        else:
            break
    return current


class OpponentManager:
    """Opponent selection + environment provisioning per episode.

    Opponent types:
        - weak/strong
        - trained/selfplay

    Modes:
        - "phaseA_weak": always 'weak'
        - "basic": 'strong'
        - "trained": 'trained'
        - "curriculum": sample from a step-based curriculum
    """

    def __init__(
        self,
        seed: int,
        opponent_mode: str,
        curriculum: Optional[str],
        trained_opponent_path: Optional[str],
        selfplay_pool: Optional[str],
        keep_mode: bool = True,
    ) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.opponent_mode = str(opponent_mode)
        self.keep_mode = bool(keep_mode)

        # Base env
        self.env_basic = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=False)

        # Curriculum stages only needed in curriculum mode.
        self.stages: Optional[List[CurriculumStage]] = None
        if self.opponent_mode == "curriculum":
            self.stages = parse_curriculum(curriculum)

        # Single trained opponent path
        self.trained_opponent_path = trained_opponent_path

        # Selfplay pool paths
        self.selfplay_paths: List[str] = []
        if selfplay_pool:
            sp = str(selfplay_pool).strip()
            p = Path(sp)
            if p.exists() and p.is_dir():
                self.selfplay_paths = sorted([str(x) for x in p.glob("*.pth")])
            else:
                self.selfplay_paths = [s.strip() for s in sp.split(",") if s.strip()]

        # Cache trained envs by model path.
        self._trained_env_cache: Dict[str, object] = {}

    # --- internal helpers -------------------------------------------------

    def _set_basic_opponent(self, weak: bool) -> None:
        """Swap BasicOpponent instance in the base environment."""
        self.env_basic.unwrapped.opponent = BasicOpponent(weak=bool(weak))

    def _get_trained_env(self, model_path: str):
        """Create/cached HockeyEnv-TrainedOpponent env for a given model path."""
        if model_path not in self._trained_env_cache:
            self._trained_env_cache[model_path] = gym.make(
                "HockeyEnv-TrainedOpponent",
                disable_env_checker=True,
                model_path=model_path,
                keep_mode=self.keep_mode,
            )
        return self._trained_env_cache[model_path]

    def _sample_from_probs(self, probs: Dict[str, float]) -> str:
        """Sample one key from a probability dict (assumes probs sum to ~1)."""
        keys = list(probs.keys())
        p = np.array([probs[k] for k in keys], dtype=np.float64)
        idx = int(self.rng.choice(len(keys), p=p))
        return keys[idx]

    # --- public API -------------------------------------------------------

    def sample_opponent_type(self, step: int) -> str:
        """Return opponent type for a given step according to current opponent_mode."""
        if self.opponent_mode == "phaseA_weak":
            return "weak"

        if self.opponent_mode == "basic":
            return "strong"

        if self.opponent_mode == "trained":
            return "trained"

        if self.opponent_mode == "curriculum":
            assert self.stages is not None
            st = get_stage_for_step(self.stages, step)
            return self._sample_from_probs(st.probs)

        raise ValueError(f"Unknown opponent_mode='{self.opponent_mode}'")

    def get_env_for_episode(self, step: int) -> Tuple[object, str]:
        """Return (env, opponent_type) for the next episode."""
        ot = self.sample_opponent_type(step)

        if ot == "weak":
            self._set_basic_opponent(weak=True)
            return self.env_basic, "weak"

        if ot == "strong":
            self._set_basic_opponent(weak=False)
            return self.env_basic, "strong"

        if ot == "trained":
            if not self.trained_opponent_path:
                raise ValueError("Opponent type 'trained' selected, but trained_opponent_path is None.")
            return self._get_trained_env(self.trained_opponent_path), "trained"

        if ot == "selfplay":
            if not self.selfplay_paths:
                raise ValueError("Opponent type 'selfplay' selected, but selfplay_pool is empty.")
            path = str(self.rng.choice(self.selfplay_paths))
            return self._get_trained_env(path), "selfplay"

        raise ValueError(f"Unknown opponent type '{ot}'")


# Training
def train_ppo_hockey(
    agent,
    rollout_buffer,
    config,
    opponent_manager,
    start_step: int,
    eval_env_weak,
    eval_env_strong,
) -> None:
    """Main PPO training loop with curriculum opponent sampling.
        - rollout collection
        - PPO updates
        - curriculum opponent switching
        - sanity diagnostics
        - evaluation + checkpointing
    """
    logging.info("Starting PPO Hockey training.")
    agent._set_model_to_train()


    # Config logging (sanity, because of mismatches)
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


    # Initial setup
    active_env, opponent_type = opponent_manager.get_env_for_episode(step=int(start_step))
    state, _ = active_env.reset(seed=int(config.seed))
    last_obs_for_bootstrap = state

    ep_return = 0.0
    ep_len = 0
    episode_idx = 0

    wandb.log({"train/opponent_type": opponent_type}, step=int(start_step))

    # scheduling
    eval_every = int(getattr(config.agent, "eval_frequency", getattr(config, "eval_frequency", 5000)))
    ckpt_every = int(config.checkpoint_frequency)
    logging.info(f"[CFG] eval_every={eval_every} checkpoint_every={ckpt_every}")

    # cached eval metrics
    _eval_reward_weak: Optional[float] = None
    win_weak: Optional[float] = None
    eval_reward_strong: Optional[float] = None
    win_strong: Optional[float] = None
    selection_score: Optional[float] = None

    # Training loop
    for step in range(int(start_step), int(config.timesteps)):
        agent._set_model_to_train()

        # action selection 
        action_policy_np, logp_np = agent.select_action(state=state)
        value_np = agent.get_value(state)

        action_policy_np = np.asarray(action_policy_np, dtype=np.float32)
        logp = float(np.asarray(logp_np).reshape(-1)[0])
        value = float(np.asarray(value_np).reshape(-1)[0])

        # env step with action repeat 
        total_reward_for_action = 0.0
        terminated = False
        truncated = False
        next_state = state
        info: Dict[str, Any] = {}

        for _ in range(int(config.action_repeats)):
            next_state, reward, terminated, truncated, info = active_env.step(action=action_policy_np)
            total_reward_for_action += float(reward)
            if terminated or truncated:
                break

        episode_end = bool(terminated or truncated)
        done_for_gae = bool(terminated)
        last_obs_for_bootstrap = next_state

        # rollout buffer 
        noise = getattr(agent, "last_noise", None)
        z = getattr(agent, "last_z", None)

        rollout_buffer.add(
            state=state,
            action=action_policy_np,
            reward=float(total_reward_for_action),
            done=done_for_gae,
            log_prob=float(logp),
            value=float(value),
            noise=noise,
            z=z,
        )

        # online sanity check
        if step % 2000 == 0:
            _online_logprob_check(
                agent=agent,
                state_np=state,
                action_np=action_policy_np,
                logp_old=float(logp),
                noise_np=noise,
                z_np=z,
                step=step,
                tol=1e-3,
            )

        ep_return += float(total_reward_for_action)
        ep_len += 1
        state = next_state

        # episode boundary
        if episode_end:
            wandb.log(
                {
                    "train/episode_return": float(ep_return),
                    "train/episode_length": int(ep_len),
                    "train/episode_idx": int(episode_idx),
                    "train/opponent_type": opponent_type,
                    "train/winner": float(info.get("winner", 0)),
                },
                step=step,
            )

            episode_idx += 1

            if getattr(config.agent, "noise_reset_on_done", False):
                agent.reset_exploration()

            active_env, opponent_type = opponent_manager.get_env_for_episode(step=step)
            state, _ = active_env.reset(seed=int(config.seed) + int(episode_idx))

            ep_return = 0.0
            ep_len = 0

        # PPO update when rollout full
        if rollout_buffer.is_full():
            last_done = bool(rollout_buffer.dones[-1, 0])
            last_value = 0.0 if last_done else float(np.asarray(agent.get_value(last_obs_for_bootstrap)).reshape(-1)[0])

            rollout_buffer.compute_returns_and_advantages(last_value=last_value)

            # buffer sanity checks (had problems)
            T = rollout_buffer.size()
            assert T > 0, "Buffer full but size() == 0 ?"

            zs_np = rollout_buffer.zs[:T]
            lp_np = rollout_buffer.log_probs[:T]

            if not np.isfinite(zs_np).all():
                raise ValueError("Non-finite zs in rollout buffer.")
            if not np.isfinite(lp_np).all():
                raise ValueError("Non-finite log_probs in rollout buffer.")

            wandb.log(
                {
                    "sanity/buf_z_abs_mean": float(np.mean(np.abs(zs_np))),
                    "sanity/buf_noise_abs_mean": float(np.mean(np.abs(rollout_buffer.noises[:T]))),
                    "sanity/buf_logp_abs_mean": float(np.mean(np.abs(lp_np))),
                },
                step=step,
            )

            _logprob_consistency_check(agent, rollout_buffer, step=step, n=256)

            # noise temporal correlation (sanity check for noise behavior across rollout)
            noises_np = rollout_buffer.noises[:T]
            if T > 2:
                x = noises_np[:, 0]
                c = np.corrcoef(x[:-1], x[1:])[0, 1] if np.std(x) > 1e-8 else 0.0
                wandb.log({"sanity/noise_lag1_corr_dim0": float(c)}, step=step)

            # optimization epochs with early stopping with KL
            for epoch in range(int(agent.ppo_epochs)):
                stop_early = False
                for mb in rollout_buffer.minibatches(int(agent.minibatch_size)):
                    metrics = agent.training_step_rollout(mb, step=step)

                    if agent.target_kl is not None and metrics.get("approx_kl", 0.0) > 2.0 * float(agent.target_kl):
                        logging.info(
                            f"Early stop PPO update at epoch {epoch} due to KL: "
                            f"{metrics['approx_kl']:.6f} > {2.0 * float(agent.target_kl):.6f}"
                        )
                        stop_early = True
                        break
                if stop_early:
                    break

            if isinstance(metrics, dict) and metrics:
                wandb.log(
                    {
                        "train/loss": metrics.get("loss", 0.0),
                        "train/loss_policy": metrics.get("loss_policy", 0.0),
                        "train/loss_value": metrics.get("loss_value", 0.0),
                        "train/loss_entropy": metrics.get("loss_entropy", 0.0),
                        "train/approx_kl": metrics.get("approx_kl", 0.0),
                        "train/clip_frac": metrics.get("clip_frac", 0.0),
                        "train/ratio_mean": metrics.get("ratio_mean", 0.0),
                        "train/noise_abs_mean": metrics.get("noise_abs_mean", 0.0),
                        "train/noise_std": metrics.get("noise_std", 0.0),
                        "train/noise_max": metrics.get("noise_max", 0.0),
                    },
                    step=step,
                )

            rollout_buffer.reset()

        # Evaluation
        if step > int(start_step) and (step % eval_every == 0):
            _eval_reward_weak, win_weak = eval_vs_basic_opponent(
                eval_env=eval_env_weak,
                agent=agent,
                seeds=EVALUATION_SEEDS,
                n_episodes=int(config.eval_episodes),
                opponent_weak=True,
                step=step,
                prefix="eval_weak",
                log_every=0,
            )

            eval_reward_strong, win_strong = eval_vs_basic_opponent(
                eval_env=eval_env_strong,
                agent=agent,
                seeds=EVALUATION_SEEDS,
                n_episodes=int(config.eval_episodes),
                opponent_weak=False,
                step=step,
                prefix="eval_strong",
                log_every=0,
            )

            selection_score = 0.2 * float(win_weak) + 0.8 * float(win_strong)

            wandb.log(
                {
                    "eval/selection_score": float(selection_score),
                    "eval/win_weak": float(win_weak),
                    "eval/win_strong": float(win_strong),
                },
                step=step,
            )

        # =========================
        # Checkpointing
        # =========================
        if step > int(start_step) and (step % ckpt_every == 0):
            if selection_score is None:
                _eval_reward_weak, win_weak = eval_vs_basic_opponent(
                    eval_env=eval_env_weak,
                    agent=agent,
                    seeds=EVALUATION_SEEDS,
                    n_episodes=int(config.eval_episodes),
                    opponent_weak=True,
                    step=step,
                    prefix="eval_weak",
                    log_every=0,
                )

                eval_reward_strong, win_strong = eval_vs_basic_opponent(
                    eval_env=eval_env_strong,
                    agent=agent,
                    seeds=EVALUATION_SEEDS,
                    n_episodes=int(config.eval_episodes),
                    opponent_weak=False,
                    step=step,
                    prefix="eval_strong",
                    log_every=0,
                )

                selection_score = 0.2 * float(win_weak) + 0.8 * float(win_strong)

                wandb.log(
                    {
                        "eval/selection_score": float(selection_score),
                        "eval/win_weak": float(win_weak),
                        "eval/win_strong": float(win_strong),
                    },
                    step=step,
                )

            run_tag = getattr(config, "run_tag", None) or getattr(config, "wandb_name_prefix", None) or "PPO"
            artifact_name = f"{run_tag}_seed{config.seed}"

            try:
                info = agent.save_checkpoint_local(
                    artifact_name=artifact_name,
                    step=step,
                    avg_eval_reward=float(eval_reward_strong),
                    avg_eval_win_ratio=float(win_strong),
                    selection_score=float(selection_score),
                    extra_metrics={"win_weak": float(win_weak), "win_strong": float(win_strong)},
                    save_dir="checkpoints",
                )
            except TypeError:
                info = agent.save_checkpoint_local(
                    artifact_name=artifact_name,
                    step=step,
                    avg_eval_reward=float(eval_reward_strong),
                    avg_eval_win_ratio=float(selection_score),
                    save_dir="checkpoints",
                )

            agent.log_checkpoint_to_wandb(
                artifact_name=artifact_name,
                step=step,
                step_path=info["step_path"],
                avg_eval_reward=float(eval_reward_strong),
                avg_eval_win_ratio=float(selection_score),
                is_best=info.get("is_best", False),
            )

            wandb.log(
                {"eval/best_selection_score_so_far": float(getattr(agent, "_eval_best_score", selection_score))},
                step=step,
            )


# Main
def main(config: TrainingConfig) -> None:
    setup_logger(config.log_level, config.file_logging)

    set_seed(int(config.seed))
    logging.info(f"[SEED] Using seed={config.seed}")

    for k, v in vars(config).items():
        logging.info(f"{k:<22}: {v!s:>12}")

    shape_env = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=True)

    eval_env_weak = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=True)
    eval_env_strong = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=False)

    shape_env.reset(seed=int(config.seed))
    eval_env_weak.reset(seed=int(config.seed) + 1000)
    eval_env_strong.reset(seed=int(config.seed) + 2000)

    shape_env.action_space.seed(int(config.seed))
    eval_env_weak.action_space.seed(int(config.seed) + 1000)
    eval_env_strong.action_space.seed(int(config.seed) + 2000)

    obs_shape = shape_env.observation_space.shape
    act_dim = shape_env.action_space.shape[0]

    logging.info(f"Obs shape: {obs_shape} | Act dim: {act_dim}")
    logging.info(f"Env action_space.low/high: {shape_env.action_space.low} / {shape_env.action_space.high}")

    agent = init_agent(
        agent_config=config.agent,
        train_env=shape_env,
        eval_env=eval_env_weak,
        state_dim=obs_shape,
        action_dim=(act_dim,),
    )

    start_step = 0
    if getattr(config, "resume_path", None):
        start_step = int(agent.load_checkpoint_local(config.resume_path))
        logging.info(f"[RESUME] Resuming from {config.resume_path} at step={start_step}")

    rollout_buffer = init_rollout_buffer(
        config=config.rollout_buffer,
        obs_shape=obs_shape,
        act_dim=act_dim,
        device=agent.device,
    )

    opponent_manager = OpponentManager(
        seed=int(config.seed),
        opponent_mode=getattr(config, "opponent_mode", "phaseA_weak"),
        curriculum=getattr(config, "curriculum", None),
        trained_opponent_path=getattr(config, "trained_opponent_path", None),
        selfplay_pool=getattr(config, "selfplay_pool", None),
        keep_mode=True,
    )

    train_ppo_hockey(
        agent=agent,
        rollout_buffer=rollout_buffer,
        config=config,
        opponent_manager=opponent_manager,
        start_step=start_step,
        eval_env_weak=eval_env_weak,
        eval_env_strong=eval_env_strong,
    )


if __name__ == "__main__":
    if "WANDB_API_KEY" in os.environ:
        try:
            wandb.login(key=os.environ["WANDB_API_KEY"])
        except Exception:
            pass

    config = TrainingCLIParser().parse_to_dataclass()

    run_group = getattr(config, "wandb_group", None) or "PPO"
    name_prefix = getattr(config, "wandb_name_prefix", None) or "PPO"
    run_name = f"{name_prefix}_seed{config.seed}"

    # optionally run tag for handling searching for checkpoints in wandb
    if not hasattr(config, "run_tag") or getattr(config, "run_tag") is None:
        setattr(config, "run_tag", name_prefix)

    with wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        mode=ENABLE_WANDB_LOGGING,
        group=run_group,
        name=run_name,
        tags=["ppo", "hockey"],
        config=vars(config),
    ):
        main(config)