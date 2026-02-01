"""@fileoverview: PPO training script for Hockey (Phase A/B with opponent curriculum)."""

import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import wandb

# IMPORTANT: registers HockeyEnv-TrainedOpponent via gym register side-effect
import src.opponents.base  # noqa: F401

from hockey.hockey_env import gym, BasicOpponent

from agents import init_agent
from replay_buffer import init_rollout_buffer
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, PROJECT_NAME, EVALUATION_SEEDS
from utils.custom_parser import TrainingCLIParser, TrainingConfig
from utils.logger import setup_logger


# =========================
# Sanity helpers
# =========================
def _logprob_consistency_check(agent, rollout_buffer, step: int, n: int = 256) -> None:
    """
    Recompute logp under CURRENT policy for stored (state, action) and compare to stored logp_old.
    If mismatch is huge, actions/logp storage is inconsistent.
    """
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
        if isinstance(out, (tuple, list)) and len(out) == 4:
            lp_new, _, _, _ = out
        else:
            lp_new, _, _ = out

        diff = (lp_new - lp_old).abs().mean().item()
        max_abs = (lp_new - lp_old).abs().max().item()

    wandb.log({"sanity/logp_absdiff_mean": diff, "sanity/logp_absdiff_max": max_abs}, step=step)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def eval_vs_basic_opponent(
    eval_env: gym.Env,
    agent,
    seeds: list[int],
    n_episodes: int,
    opponent_weak: bool,
    step: int,
    prefix: str,
    log_every: int = 0,
) -> tuple[float, float]:
    """
    Evaluate agent vs BasicOpponent weak/strong by swapping eval_env.unwrapped.opponent.
    Returns (avg_reward, win_ratio).
    """
    eval_env.unwrapped.opponent = BasicOpponent(weak=bool(opponent_weak))

    episode_rewards: list[float] = []
    episode_wins: list[int] = []

    agent._set_model_to_eval()  # make select_action deterministic

    try:
        with torch.no_grad():
            for ep in range(int(n_episodes)):
                seed = int(seeds[ep % len(seeds)])
                obs, info = eval_env.reset(seed=seed)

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
    start_step: int
    probs: Dict[str, float]  # e.g. {"weak":0.8,"strong":0.2}


def parse_curriculum(curriculum: Optional[str]) -> List[CurriculumStage]:
    """
    Format:
      "0:weak=1.0;200000:weak=0.8,strong=0.2;600000:strong=0.5,trained=0.5"

    Allowed opponent types: weak, strong, trained, selfplay
    Probs are normalized per stage.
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
    current = stages[0]
    for st in stages:
        if st.start_step <= step:
            current = st
        else:
            break
    return current


class OpponentManager:
    """
    Choose opponent per episode.

    - weak/strong: reuse one base env (Hockey-One-v0), swap opponent:
        env_basic.unwrapped.opponent = BasicOpponent(weak=True/False)
    - trained/selfplay: use HockeyEnv-TrainedOpponent, created per model_path (cached)
    """

    def __init__(
        self,
        seed: int,
        opponent_mode: str,                 # "phaseA_weak" | "basic" | "trained" | "curriculum"
        curriculum: Optional[str],
        trained_opponent_path: Optional[str],
        selfplay_pool: Optional[str],
        keep_mode: bool = True,
    ):
        self.rng = np.random.default_rng(int(seed))
        self.opponent_mode = str(opponent_mode)
        self.keep_mode = bool(keep_mode)

        # Base env always exists (we swap weak/strong opponent here)
        self.env_basic = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=False)

        # Curriculum stages only if needed
        self.stages: Optional[List[CurriculumStage]] = None
        if self.opponent_mode == "curriculum":
            self.stages = parse_curriculum(curriculum)

        # trained opponent path
        self.trained_opponent_path = trained_opponent_path

        # selfplay pool paths
        self.selfplay_paths: List[str] = []
        if selfplay_pool:
            sp = str(selfplay_pool).strip()
            p = Path(sp)
            if p.exists() and p.is_dir():
                self.selfplay_paths = sorted([str(x) for x in p.glob("*.pth")])
            else:
                self.selfplay_paths = [s.strip() for s in sp.split(",") if s.strip()]

        # cache trained envs by path
        self._trained_env_cache: Dict[str, object] = {}

    def _set_basic_opponent(self, weak: bool) -> None:
        u = self.env_basic.unwrapped
        u.opponent = BasicOpponent(weak=bool(weak))

    def _get_trained_env(self, model_path: str):
        if model_path not in self._trained_env_cache:
            self._trained_env_cache[model_path] = gym.make(
                "HockeyEnv-TrainedOpponent",
                disable_env_checker=True,
                model_path=model_path,
                keep_mode=self.keep_mode,
            )
        return self._trained_env_cache[model_path]

    def _sample_from_probs(self, probs: Dict[str, float]) -> str:
        keys = list(probs.keys())
        p = np.array([probs[k] for k in keys], dtype=np.float64)
        idx = int(self.rng.choice(len(keys), p=p))
        return keys[idx]

    def sample_opponent_type(self, step: int) -> str:
        # Phase A legacy mode: always weak
        if self.opponent_mode == "phaseA_weak":
            return "weak"

        # basic: always strong
        if self.opponent_mode == "basic":
            return "strong"

        # trained: always trained
        if self.opponent_mode == "trained":
            return "trained"

        # curriculum
        if self.opponent_mode == "curriculum":
            assert self.stages is not None
            st = get_stage_for_step(self.stages, step)
            return self._sample_from_probs(st.probs)

        raise ValueError(f"Unknown opponent_mode='{self.opponent_mode}'")

    def get_env_for_episode(self, step: int) -> Tuple[object, str]:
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


# =========================
# Training
# =========================
def train_ppo_hockey(
    agent,
    rollout_buffer,
    config,
    opponent_manager,
    start_step: int,
    eval_env_weak,
    eval_env_strong,
) -> None:
    logging.info("Starting PPO Hockey training (Phase A/B).")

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

    # pick initial env/opponent for the first episode
    active_env, opponent_type = opponent_manager.get_env_for_episode(step=int(start_step))
    state, _ = active_env.reset(seed=int(config.seed))
    last_obs_for_bootstrap = state

    ep_return = 0.0
    ep_len = 0
    episode_idx = 0

    # log first opponent
    wandb.log({"train/opponent_type": opponent_type}, step=int(start_step))

    for step in range(int(start_step), int(config.timesteps)):
        # --- sample action (train-mode): returns (action, logp) ---
        action_policy_np, logp_np = agent.select_action(state=state)
        value_np = agent.get_value(state)

        action_policy_np = np.asarray(action_policy_np, dtype=np.float32)
        logp = float(np.asarray(logp_np).reshape(-1)[0])
        value = float(np.asarray(value_np).reshape(-1)[0])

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

        done_for_gae = bool(terminated)
        reset_env = bool(terminated or truncated)

        last_obs_for_bootstrap = next_state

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
                    "train/opponent_type": opponent_type,  # which opponent was used for this episode
                    "train/winner": float(info.get("winner", 0)),
                },
                step=step,
            )
            episode_idx += 1

            # NEW: select opponent per new episode (curriculum)
            active_env, opponent_type = opponent_manager.get_env_for_episode(step=step)
            state, _ = active_env.reset(seed=int(config.seed) + int(episode_idx))
            ep_return = 0.0
            ep_len = 0

        # Update when rollout is full
        if rollout_buffer.is_full():
            if done_for_gae:
                last_value = 0.0
            else:
                last_value = float(np.asarray(agent.get_value(last_obs_for_bootstrap)).reshape(-1)[0])

            rollout_buffer.compute_returns_and_advantages(last_value=last_value)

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

            _logprob_consistency_check(agent, rollout_buffer, step=step, n=256)

            for epoch in range(int(agent.ppo_epochs)):
                stop_early = False
                for mb in rollout_buffer.minibatches(int(agent.minibatch_size)):
                    metrics = agent.training_step_rollout(mb, step=step)

                    if agent.target_kl is not None:
                        if metrics.get("approx_kl", 0.0) > 2.0 * float(agent.target_kl):
                            logging.info(
                                f"Early stop PPO update at epoch {epoch} due to KL: "
                                f"{metrics['approx_kl']:.6f} > {2.0 * float(agent.target_kl):.6f}"
                            )
                            stop_early = True
                            break
                if stop_early:
                    break

            rollout_buffer.reset()

        # CHECKPOINTING
        if step > int(start_step) and (step % int(config.checkpoint_frequency) == 0):
            # Evaluate vs WEAK (fixed eval env)
            eval_reward_weak, win_weak = eval_vs_basic_opponent(
                eval_env=eval_env_weak,
                agent=agent,
                seeds=EVALUATION_SEEDS,
                n_episodes=int(config.eval_episodes),
                opponent_weak=True,
                step=step,
                prefix="eval_weak",
                log_every=0,
            )

            # Evaluate vs STRONG (fixed eval env)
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

            # Selection score (weighted)
            selection_score = 0.2 * float(win_weak) + 0.8 * float(win_strong)

            wandb.log(
                {
                    "eval/selection_score": float(selection_score),
                    "eval/win_weak": float(win_weak),
                    "eval/win_strong": float(win_strong),
                },
                step=step,
            )

            # Use run_tag if present, fallback to group/prefix
            run_tag = getattr(config, "run_tag", None) or getattr(config, "wandb_name_prefix", None) or "PPO"
            artifact_name = f"{run_tag}_seed{config.seed}"

            # IMPORTANT:
            # best.pth should be chosen by SELECTION SCORE, not only strong win.
            # We pass selection_score as avg_eval_win_ratio to reuse existing "best" logic.
            try:
                info = agent.save_checkpoint_local(
                    artifact_name=artifact_name,
                    step=step,
                    avg_eval_reward=float(eval_reward_strong),
                    avg_eval_win_ratio=float(win_strong),
                    selection_score=float(selection_score),        
                    extra_metrics={
                        "win_weak": float(win_weak),
                        "win_strong": float(win_strong),
                    },
                    save_dir="checkpoints",
                )
            except TypeError:
                # If your save_checkpoint_local signature is still old (no extra args), this works.
                # If you added params like selection_score/extra_metrics, keep them there.
                info = agent.save_checkpoint_local(
                    artifact_name=artifact_name,
                    step=step,
                    avg_eval_reward=float(eval_reward_strong),
                    avg_eval_win_ratio=float(selection_score),
                    save_dir="checkpoints",
                )

            # Optional: upload to W&B as artifact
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


# =========================
# Main
# =========================
def main(config: TrainingConfig) -> None:
    setup_logger(config.log_level, config.file_logging)

    set_seed(int(config.seed))
    logging.info(f"[SEED] Using seed={config.seed}")

    for k, v in vars(config).items():
        logging.info(f"{k:<22}: {v!s:>12}")

    # NOTE: we still create one env for shapes + agent init
    # (actual training env is selected per episode by OpponentManager)
    shape_env = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=True)

    # Two fixed eval envs (metrics you care about)
    eval_env_weak = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=True)
    eval_env_strong = gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=False)

    shape_env.reset(seed=int(config.seed))
    eval_env_weak.reset(seed=int(config.seed) + 12345)
    eval_env_strong.reset(seed=int(config.seed) + 54321)

    shape_env.action_space.seed(int(config.seed))
    eval_env_weak.action_space.seed(int(config.seed) + 12345)
    eval_env_strong.action_space.seed(int(config.seed) + 54321)

    obs_shape = shape_env.observation_space.shape
    act_dim = shape_env.action_space.shape[0]

    logging.info(f"Obs shape: {obs_shape} | Act dim: {act_dim}")
    logging.info(f"Env action_space.low/high: {shape_env.action_space.low} / {shape_env.action_space.high}")

    # IMPORTANT: init_agent needs some eval_env object, but our real eval happens via eval_env_weak/strong.
    # We pass eval_env_weak here for compatibility.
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

    assert config.rollout_buffer is not None, "PPO requires rollout buffer."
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

    # default naming
    run_group = getattr(config, "wandb_group", None) or "PPO"
    name_prefix = getattr(config, "wandb_name_prefix", None) or "PPO"
    run_name = f"{name_prefix}_seed{config.seed}"

    # optionally set run_tag to improve checkpoint artifact naming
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
