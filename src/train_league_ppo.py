"""
@author: Dominique Mayer
@fileoverview: PPO-only League Training.

@description
League training using PPO and a rollout buffer.
It contains:
- fixed weak + strong baseline opponents
- snapshot-based self-play via MainAgentRole

Supports:
- loading a pretrained MAIN agent via --resume_path
- PFSP matchmaking
- optional baseline mix
- proper PPO logging (loss, KL, clip_frac, ...)
- log-prob consistency for PPO correctness & Noise
"""
# ruff: noqa: ANN001
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import wandb

from hockey.hockey_env import HockeyEnv_BasicOpponent

from agents import init_agent
from configs import LeagueTrainingConfig
from league import MainAgentRole, MainExploiterRole
from league.evaluation import LeagueEvaluator
from league.matchmaking import ClassicMatchmaker, EloScorer, PayOffMatrix
from league.opponent_pool import OpponentPool
from league.orchestrator import LeagueWorker, Orchestrator
from opponents.basic_opponent_wrapper import BasicOpponentWrapper
from replay_buffer import init_rollout_buffer
from utils import LeagueCLIParser, setup_logger
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, PROJECT_NAME


# Logging helper
def _wandb_log(data: dict, step: int, total_steps: Optional[int] = None, main_steps: Optional[int] = None) -> None:
    """Thin wrapper around wandb.log() with optional shared counters."""
    if not data:
        return
    if total_steps is not None:
        data["total_steps"] = int(total_steps)
    if main_steps is not None:
        data["main_steps"] = int(main_steps)
    wandb.log(data, step=int(step))


def _progress(total_steps: int, main_steps: int, config: LeagueTrainingConfig) -> int:
    """Select x-axis for logging (either total steps with exploiter or main-only steps)."""
    return main_steps if config.timesteps_main_only else total_steps


# PPO sanity check
def _logprob_consistency_check_ppo(agent, rollout_buffer, step: int, n: int = 256, tag: str = "main") -> None:
    """Recompute PPO log-probs from stored (state, z, noise) and log abs-diff.

    Safety check for PPO correctness, especially important when colored noise
    affects the behavior distribution during rollout collection
    """
    states = getattr(rollout_buffer, "states", None)
    actions = getattr(rollout_buffer, "actions", None)
    logp_old = getattr(rollout_buffer, "log_probs", None)
    zs = getattr(rollout_buffer, "zs", None)

    if states is None or actions is None or logp_old is None or zs is None:
        return

    N = int(states.shape[0])
    if N <= 0:
        return

    idx = np.random.permutation(N)[: min(n, N)]
    st = torch.tensor(states[idx], device=agent.device, dtype=torch.float32)
    ac = torch.tensor(actions[idx], device=agent.device, dtype=torch.float32)
    zt = torch.tensor(zs[idx], device=agent.device, dtype=torch.float32)
    lp_old_t = torch.tensor(logp_old[idx], device=agent.device, dtype=torch.float32).view(-1)

    noise_tensor = None
    noise_arr = getattr(rollout_buffer, "noises", None)
    if noise_arr is not None:
        try:
            noise_tensor = torch.tensor(noise_arr[idx], device=agent.device, dtype=torch.float32)
        except Exception:
            noise_tensor = None

    with torch.no_grad():
        lp_new = agent.evaluate_actions(st, ac, noises=noise_tensor, zs=zt)[0].view(-1)
        diff = (lp_new - lp_old_t).abs()

    _wandb_log(
        {
            f"sanity/{tag}/logp_absdiff_mean": float(diff.mean().item()),
            f"sanity/{tag}/logp_absdiff_max": float(diff.max().item()),
        },
        step=step,
    )


# Training loop
def train_league_ppo(
    orchestrator: Orchestrator,
    main_worker: LeagueWorker,
    main_agent_id: int,
    config: LeagueTrainingConfig,
    rollout_buffer,
    evaluator: Optional[LeagueEvaluator],
    exploiter_worker: Optional[LeagueWorker] = None,
    exploiter_id: Optional[int] = None,
    exploiter_rollout_buffer=None,
) -> None:
    """Run league training for MAIN (and optional exploiter).
    """
    total_steps = 0
    main_steps = 0
    total_episodes = 0

    last_bootstrap_obs = {}
    last_bootstrap_terminated = {}

    last_eval_step = 0
    last_checkpoint_step = 0

    workers = [("main_agent", main_worker, main_agent_id, rollout_buffer)]
    if exploiter_worker is not None and exploiter_id is not None and exploiter_rollout_buffer is not None:
        workers.append(("main_exploiter", exploiter_worker, exploiter_id, exploiter_rollout_buffer))

    while _progress(total_steps, main_steps, config) < config.timesteps:
        for tag, worker, agent_id, rb in workers:
            agent = orchestrator.get_opponent_pool().get_opponent(agent_id)
            result = worker.run_episode(agent_id=agent_id)

            ep_steps = int(result["steps"])
            total_steps += ep_steps
            total_episodes += 1

            if agent_id == main_agent_id:
                main_steps += ep_steps

            global_step = _progress(total_steps, main_steps, config)

            _wandb_log(
                {
                    f"{tag}/episode_score": float(result["score_main"]),
                    f"{tag}/opponent_score": float(result["score_opponent"]),
                    f"{tag}/episode_steps": ep_steps,
                    f"{tag}/win_rate": float(worker.get_role().win_rate),
                    "total_episodes": int(total_episodes),
                },
                step=global_step,
                total_steps=total_steps,
                main_steps=main_steps,
            )

            # Add transitions to rollout buffer
            for transition in result["transitions"]:
                rb.add(
                    state=transition.state,
                    action=transition.action,
                    reward=transition.reward,
                    done=bool(transition.done_for_gae),
                    log_prob=transition.log_prob,
                    value=transition.value,
                    noise=getattr(transition, "noise", None) if tag == "main_agent" else None,
                    z=getattr(transition, "z", None),
                )

                last_bootstrap_obs[tag] = transition.next_state
                last_bootstrap_terminated[tag] = bool(transition.terminated)

                # PPO update when rollout buffer is full
                if rb.is_full():
                    if last_bootstrap_terminated.get(tag, False) or last_bootstrap_obs.get(tag) is None:
                        last_value = 0.0
                    else:
                        last_value = float(np.asarray(agent.get_value(last_bootstrap_obs[tag])).reshape(-1)[0])

                    rb.compute_returns_and_advantages(last_value=last_value)

                    _logprob_consistency_check_ppo(agent, rb, global_step, tag=tag)

                    metrics = {}
                    for epoch in range(int(agent.ppo_epochs)):
                        stop_early = False
                        for mb in rb.minibatches(int(agent.minibatch_size)):
                            metrics = agent.training_step_rollout(mb, step=global_step)
                            if agent.target_kl is not None and metrics.get("approx_kl", 0.0) > 2.0 * float(agent.target_kl):
                                stop_early = True
                                break
                        if stop_early:
                            break

                    noise_arr = getattr(rb, "noises", None)
                    noise_metrics = {}
                    if noise_arr is not None:
                        try:
                            abs_mean = float(np.mean(np.abs(noise_arr)))
                            std = float(np.std(noise_arr))
                            max_val = float(np.max(np.abs(noise_arr)))
                            noise_metrics = {
                                f"{tag}/noise_abs_mean": abs_mean,
                                f"{tag}/noise_std": std,
                                f"{tag}/noise_max": max_val,
                            }
                        except Exception:
                            pass

                    rb.reset()

                    _wandb_log(
                        {
                            f"{tag}/loss": float(metrics.get("loss", 0.0)),
                            f"{tag}/loss_policy": float(metrics.get("loss_policy", 0.0)),
                            f"{tag}/loss_value": float(metrics.get("loss_value", 0.0)),
                            f"{tag}/loss_entropy": float(metrics.get("loss_entropy", 0.0)),
                            f"{tag}/approx_kl": float(metrics.get("approx_kl", 0.0)),
                            f"{tag}/clip_frac": float(metrics.get("clip_frac", 0.0)),
                            **noise_metrics,
                        },
                        step=global_step,
                    )

            # main exploiter reset handling
            if tag == "main_exploiter" and worker.check_exploiter_reset():
                main_agent = orchestrator.get_opponent_pool().get_opponent(main_agent_id)
                agent.copy_weights_from(main_agent)
                rb.reset()
                worker.reset_exploiter_stats()

        # Evaluation
        if (
            evaluator is not None
            and global_step - last_eval_step >= config.eval_frequency
            and global_step > config.warmup_steps
        ):
            last_eval_step = global_step
            main_agent = orchestrator.get_opponent_pool().get_opponent(main_agent_id)
            eval_metrics = evaluator.evaluate_all(main_agent, step=global_step)
            _wandb_log(eval_metrics, step=global_step)

        # Checkpoint
        if (
            global_step - last_checkpoint_step >= config.checkpoint_frequency
            and global_step > config.warmup_steps
        ):
            last_checkpoint_step = global_step
            main_agent = orchestrator.get_opponent_pool().get_opponent(main_agent_id)
            main_agent.save_checkpoint_without_eval(
                artifact_name="PPO_main_agent",
                step=global_step,
                avg_eval_reward=0.0,
                avg_eval_win_ratio=0.0,
            )

    logging.info("Training finished.")


# Main
def main() -> None:
    """League training."""
    config: LeagueTrainingConfig = LeagueCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)

    train_env = HockeyEnv_BasicOpponent()
    state_shape = train_env.observation_space.shape
    action_dim = int(train_env.action_space.shape[0])

    wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING)
    wandb.config.update(vars(config))

    opponent_pool = OpponentPool(max_pool_size=config.opponent_pool_size)
    payoff_matrix = PayOffMatrix(config.opponent_pool_size)
    elo_scorer = EloScorer(config.initial_elo, config.k_factor)

    matchmaker = ClassicMatchmaker(
        main_agent_id=0,
        payoff_matrix=payoff_matrix,
        scorer=elo_scorer,
        epsilon_pfsp=config.pfsp_epsilon,
    )

    orchestrator = Orchestrator(opponent_pool, matchmaker)

    weak = BasicOpponentWrapper(weak=True, name="weak")
    strong = BasicOpponentWrapper(weak=False, name="strong")

    weak_id, _ = opponent_pool.add_agent(weak, never_delete=True)
    strong_id, _ = opponent_pool.add_agent(strong, never_delete=True)

    if getattr(config, "main_baseline_mix", False):
        matchmaker.set_main_baseline_mix(
            enabled=True,
            weak_id=weak_id,
            strong_id=strong_id,
            weak_pct=float(getattr(config, "main_baseline_weak_pct", 0.0)),
            strong_pct=float(getattr(config, "main_baseline_strong_pct", 0.0)),
        )

    payoff_matrix.add_agent(weak_id)
    payoff_matrix.add_agent(strong_id)

    elo_scorer.add_agent(weak_id)
    elo_scorer.add_agent(strong_id)

    main_agent = init_agent(
        agent_config=config.agent,
        state_dim=state_shape,
        action_dim=(action_dim,),
        train_env=train_env,
        eval_env=None,
    )

    if config.resume_path:
        main_agent.load_checkpoint_local(config.resume_path)

    main_id, _ = opponent_pool.add_agent(main_agent, never_delete=True)
    payoff_matrix.add_agent(main_id)
    elo_scorer.add_agent(main_id)

    matchmaker.set_main_agent_id(main_id)

    main_role = MainAgentRole(
        agent_id=main_id,
        snapshot_interval=config.main_agent_snapshot_frequency,
    )

    main_worker = LeagueWorker(
        env=train_env,
        orchestrator=orchestrator,
        role=main_role,
        action_repeats=config.action_repeats,
    )

    evaluator = LeagueEvaluator(
        num_episodes_per_opponent=config.eval_episodes,
        include_exploiter=False,
        exploiter=None,
    )

    rollout_buffer = init_rollout_buffer(
        config=config.rollout_buffer,
        obs_shape=state_shape,
        act_dim=action_dim,
        device=main_agent.device,
    )

    exploiter_worker = None
    exploiter_id = None
    exploiter_rollout_buffer = None

    if getattr(config, "enable_main_exploiter", False):
        logging.info("Initializing MAIN EXPLOITER (PPO)...")

        exploiter_env = HockeyEnv_BasicOpponent()
        exploiter_agent = init_agent(
            agent_config=config.agent,
            state_dim=state_shape,
            action_dim=(action_dim,),
            train_env=exploiter_env,
            eval_env=None,
        )
        exploiter_agent.copy_weights_from(main_agent)

        exploiter_id, _ = opponent_pool.add_agent(exploiter_agent, never_delete=True)
        payoff_matrix.add_agent(exploiter_id)
        elo_scorer.add_agent(exploiter_id)

        exploiter_role = MainExploiterRole(
            agent_id=exploiter_id,
            reset_win_rate_threshold=getattr(config, "main_exploiter_reset_win_rate_threshold", 0.55),
            min_games_before_reset=getattr(config, "main_exploiter_min_games_before_reset", 250),
        )

        exploiter_worker = LeagueWorker(
            env=exploiter_env,
            orchestrator=orchestrator,
            role=exploiter_role,
            action_repeats=config.action_repeats,
        )

        matchmaker.set_main_live_exploiter(
            exploiter_id,
            pct=float(getattr(config, "main_live_exploiter_pct", 0.05)),
        )

        exploiter_rollout_buffer = init_rollout_buffer(
            config=config.rollout_buffer,
            obs_shape=state_shape,
            act_dim=action_dim,
            device=exploiter_agent.device,
        )

    train_league_ppo(
        orchestrator=orchestrator,
        main_worker=main_worker,
        main_agent_id=main_id,
        config=config,
        rollout_buffer=rollout_buffer,
        evaluator=evaluator,
        exploiter_worker=exploiter_worker,
        exploiter_id=exploiter_id,
        exploiter_rollout_buffer=exploiter_rollout_buffer,
    )


if __name__ == "__main__":
    main()