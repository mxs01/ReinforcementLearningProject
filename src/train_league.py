"""
@fileoverview Main entry point for training a league of agents.
@description This script sets up the league orchestrator, opponent pool,
matchmaker, and agents, and starts the training process using AlphaStar-inspired
population-based training with PFSP (Prioritized Fictitious Self-Play).
"""

import logging
import os
from collections.abc import Mapping, Sequence
from typing import Optional
import torch.multiprocessing as mp
import numpy as np
import torch

from hockey.hockey_env import HockeyEnv_BasicOpponent
import wandb
from agents import init_agent
from agents.A_TD3 import ATD3Agent
from agents.TD3 import TD3Agent
from league import MainAgentRole, MainExploiterRole, LeagueExploiterRole
from league.orchestrator import Orchestrator, LeagueWorker
from league.opponent_pool import OpponentPool
from league.matchmaking import ClassicMatchmaker, PayOffMatrix, EloScorer
from league.evaluation import LeagueEvaluator
from opponents.basic_opponent_wrapper import BasicOpponentWrapper
from replay_buffer import init_replay_buffer, init_rollout_buffer
from utils import LeagueCLIParser, setup_logger
from utils.utils import RunningRewardNormalizer
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, PROJECT_NAME
from configs import LeagueTrainingConfig
from replay_buffer import AbstractReplayBuffer


def _is_loggable_role(role_name: str) -> bool:
    """Return True if role should create W&B dashboard entries."""
    return role_name in {"main_agent", "main_exploiter", "league_exploiter"}


def _wandb_log(data: dict, step: int, total_steps: int | None = None, main_steps: int | None = None) -> None:
    if not data:
        return
    if total_steps is not None:
        data["total_steps"] = total_steps
    if main_steps is not None:
        data["main_steps"] = main_steps
    wandb.log(data, step=step)


def _logprob_consistency_check_ppo(
    agent: object,
    rollout_buffer: object,
    step: int,
    role_name: str,
    n: int = 256,
) -> None:
    """
    Recompute logp under CURRENT policy for stored (state, action) and compare to stored logp_old.
    If mismatch is huge, actions/logp storage is inconsistent (e.g., tanh-squash mismatch).
    """
    states = getattr(rollout_buffer, "states", None)
    actions = getattr(rollout_buffer, "actions", None)
    logp_old = getattr(rollout_buffer, "log_probs", None)

    if states is None or actions is None or logp_old is None:
        return

    N = int(states.shape[0])
    if N <= 0:
        return

    idx = np.random.permutation(N)[: min(int(n), N)]

    st = torch.tensor(states[idx], device=agent.device, dtype=torch.float32)
    ac = torch.tensor(actions[idx], device=agent.device, dtype=torch.float32)
    lp_old = torch.tensor(
        logp_old[idx], device=agent.device, dtype=torch.float32)
    lp_old = lp_old.view(-1)

    with torch.no_grad():
        pink = getattr(rollout_buffer, "pink_noises", None)
        pnk = None
        if pink is not None:
            pnk = torch.tensor(
                pink[idx], device=agent.device, dtype=torch.float32)
        out = agent.evaluate_actions(st, ac, pink_noises=pnk)

        # Support both (logp, entropy, value, dbg) and (logp, entropy, value)
        if isinstance(out, (tuple, list)) and len(out) >= 1:
            lp_new = out[0]
            lp_new = lp_new.view(-1)
        else:
            return

        diff = (lp_new - lp_old).abs()
        diff_mean = float(diff.mean().item())
        diff_max = float(diff.max().item())

    _wandb_log(
        {
            f"{role_name}/sanity/logp_absdiff_mean": diff_mean,
            f"{role_name}/sanity/logp_absdiff_max": diff_max,
        },
        step=step,
    )


def train_league(
    orchestrator: Orchestrator,
    main_worker: LeagueWorker,
    exploiter_workers: list[LeagueWorker],
    main_agent_id: int,
    main_exploiter_id: Optional[int],
    league_exploiter_id: Optional[int],
    config: LeagueTrainingConfig,
    replay_buffers: dict[int, AbstractReplayBuffer],
    rollout_buffers: Optional[dict[int, object]] = None,
    evaluator: Optional[LeagueEvaluator] = None,
    logging_enabled: bool = True,
) -> None:
    """League based training loop with baseline evaluation.

    Args:
        orchestrator: League orchestrator managing pool and matchmaking
        main_worker: LeagueWorker for main agent
        exploiter_workers: List of LeagueWorkers for exploiters
        main_agent_id: ID of main agent in the pool
        main_exploiter_id: ID of main exploiter in the pool (if enabled)
        league_exploiter_id: ID of league exploiter in the pool (if enabled)
        config: Training configuration
        replay_buffers: Replay buffers for experience storage (separate per training agent)
        evaluator: LeagueEvaluator for baseline evaluation (Hockey-One-v0)
        logging_enabled: Whether to log to W&B, default True (only needed for A-TD3 agent)
    """

    logging.info("Starting league training loop...")

    # --- W&B: force a single consistent step axis for ALL logs (also inside agents) ---
    # TD3Agent.training_step() calls wandb.log(metrics) WITHOUT step -> causes chart step mismatch.
    # We monkeypatch wandb.log to inject step=global_step if missing.
    if logging_enabled and not hasattr(train_league, "_wandb_log_patched"):
        train_league._wandb_log_patched = True
        # mutable ref for current step
        train_league._wandb_step_ref = {"step": 0}
        _orig_wandb_log = wandb.log

        def _wandb_log_with_step(
            data: Mapping[str, float] | None = None,
            *args: Sequence[object],
            **kwargs: object,
        ) -> None:
            # If caller didn't pass step, enforce our global step
            data_dict: dict[str, float] = {} if data is None else dict(data)
            if "step" not in kwargs or kwargs["step"] is None:
                kwargs["step"] = int(train_league._wandb_step_ref["step"])
            _orig_wandb_log(data_dict, *args, **kwargs)
            return None

        wandb.log = _wandb_log_with_step  # type: ignore[attr-defined]

    total_episodes = 0
    total_steps = 0
    all_workers = [main_worker, *exploiter_workers]
    agent_steps = {worker.get_role().agent_id: 0 for worker in all_workers}

    # PPO: track last transition end-state per training agent for correct flush bootstrapping
    last_bootstrap_obs: dict[int, np.ndarray] = {}
    last_bootstrap_terminated: dict[int, bool] = {}

    # Off-policy: count gradient updates per agent (monotonic logging step)
    if not hasattr(train_league, "_train_updates"):
        train_league._train_updates = {aid: 0 for aid in agent_steps.keys()}

    while total_steps < config.timesteps:
        # Run episodes for all workers
        for worker in all_workers:
            agent_id = worker.get_role().agent_id
            agent = orchestrator.get_opponent_pool().get_opponent(agent_id)
            replay_buffer = None

            if config.agent.agent_mode.upper() != "PPO":
                replay_buffer = replay_buffers.get(agent_id)
                if replay_buffer is None:
                    raise ValueError(
                        f"Missing replay buffer for agent_id={agent_id}. Expected one buffer per training agent.")

            # Run an episode
            result = worker.run_episode(agent_id=agent_id)

            total_steps += result["steps"]
            agent_steps[agent_id] += result["steps"]
            total_episodes += 1
            # --- Consistent step axis ---
            global_step = agent_steps[main_agent_id] if config.timesteps_main_only else total_steps
            # update global step for patched wandb.log (affects logs inside agents too)
            if logging_enabled and hasattr(train_league, "_wandb_step_ref"):
                train_league._wandb_step_ref["step"] = int(global_step)

            # Log episode results
            logging.debug(
                f"Episode {total_episodes} | Agent {agent_id} ({worker.get_role().role.name}) | "
                f"Steps: {result['steps']} | Score: {result['score_main']:.2f} vs {result['score_opponent']:.2f} | "
                f"Opponent: {result['opponent_id']}"
            )

            # WandB logging - only for main agent and exploiters (avoid extra dashboards)
            # main_agent, main_exploiter, league_exploiter
            role_name = worker.get_role().role.name.lower()
            if logging_enabled and _is_loggable_role(role_name):
                _wandb_log(
                    {
                        f"{role_name}/episode_score": result["score_main"],
                        f"{role_name}/opponent_score": result["score_opponent"],
                        f"{role_name}/episode_steps": result["steps"],
                        f"{role_name}/win_rate": worker.get_role().win_rate,
                        "total_episodes": total_episodes,
                    },
                    step=global_step,
                    total_steps=total_steps,
                    main_steps=agent_steps[main_agent_id],
                )

            if result["snapshot_taken"]:
                logging.info(f"Snapshot taken for agent {agent_id}")
                if logging_enabled:
                    _wandb_log(
                        {"snapshots/count": len(
                            orchestrator.get_opponent_pool().get_agent_ids())},
                        step=global_step,
                        total_steps=total_steps,
                        main_steps=agent_steps[main_agent_id],
                    )

            if config.agent.agent_mode.upper() == "PPO":
                if rollout_buffers is None:
                    raise ValueError(
                        "Missing rollout_buffers for PPO training.")
                rollout_buffer = rollout_buffers.get(agent_id)
                if rollout_buffer is None:
                    raise ValueError(
                        f"Missing rollout buffer for agent_id={agent_id}. Expected one buffer per training agent.")

                # Add transitions to rollout buffer (on-policy)
                last_obs_for_bootstrap = None
                last_terminated = False
                metrics = {}

                for transition in result["transitions"]:
                    if transition.log_prob is None or transition.value is None:
                        raise ValueError(
                            "PPO transition is missing log_prob/value. Check LeagueWorker.run_episode().")

                    pink = None
                    if agent_id == main_agent_id:
                        # PPOAgent sets this in _select_action_train; None if disabled
                        pink = getattr(transition, "pink_noise", None)

                    assert transition.done_for_gae is not None, "PPO requires done_for_gae (terminated-only). Check LeagueWorker TransitionState."
                    rollout_buffer.add(
                        state=transition.state,
                        action=transition.action,
                        reward=transition.reward,
                        done=bool(transition.done_for_gae),
                        log_prob=transition.log_prob,
                        value=transition.value,
                        pink_noise=pink,
                    )

                    last_obs_for_bootstrap = transition.next_state
                    last_terminated = bool(
                        transition.terminated) if transition.terminated is not None else False
                    _last_truncated = bool(
                        transition.truncated) if transition.truncated is not None else False
                    # Keep latest end-of-step info for end-of-training flush
                    last_bootstrap_obs[agent_id] = transition.next_state
                    last_bootstrap_terminated[agent_id] = last_terminated

                    # PPO update whenever rollout buffer is full
                    if rollout_buffer.is_full():
                        if last_terminated:
                            # true terminal -> no bootstrap
                            last_value = 0.0
                        else:
                            # truncated OR ongoing episode -> bootstrap
                            last_value = float(np.asarray(agent.get_value(
                                last_obs_for_bootstrap)).reshape(-1)[0])

                        rollout_buffer.compute_returns_and_advantages(
                            last_value=last_value)
                        # PPO epochs/minibatches
                        for epoch in range(int(agent.ppo_epochs)):
                            stop_early = False
                            for mb in rollout_buffer.minibatches(int(agent.minibatch_size)):
                                metrics = agent.training_step_rollout(
                                    mb, step=global_step)
                                if agent.target_kl is not None:
                                    if metrics.get("approx_kl", 0.0) > 2.0 * float(agent.target_kl):
                                        stop_early = True
                                        break
                            if stop_early:
                                break

                        rollout_buffer.reset()

                        if not hasattr(train_league, "_ppo_updates"):
                            train_league._ppo_updates = 0
                        train_league._ppo_updates += 1

                        if _is_loggable_role(role_name):
                            _wandb_log(
                                {
                                    f"{role_name}/ppo_updates": train_league._ppo_updates,
                                    f"{role_name}/loss_policy": metrics.get("loss_policy", 0.0),
                                    f"{role_name}/loss_value": metrics.get("loss_value", 0.0),
                                    f"{role_name}/loss_entropy": metrics.get("loss_entropy", 0.0),
                                    f"{role_name}/loss": metrics.get("loss", 0.0),
                                    f"{role_name}/approx_kl": metrics.get("approx_kl", 0.0),
                                    f"{role_name}/clip_frac": metrics.get("clip_frac", 0.0),
                                },
                                step=global_step,
                            )
            else:
                # Add transitions to replay buffer
                for transition in result["transitions"]:
                    replay_buffer.add_experience(
                        state=transition.state,
                        action=transition.action,
                        reward=transition.reward,
                        next_state=transition.next_state,
                        done=transition.done,
                    )

                # Training steps per agent - train proportionally to episode length
                # This matches the standard training ratio of ~1 training step per env step
                loss = None
                num_train_steps = 0
                if agent_steps[agent_id] > config.warmup_steps:
                    num_train_steps = max(
                        1, result["steps"] // config.train_frequency)

                    # W&B step MUST stay monotonic with the run's global_step.
                    # Keep all gradient-update logs on the same global_step to avoid W&B dropping later logs.
                    for _ in range(num_train_steps):
                        # keep update counter (only for debug/logging)
                        train_league._train_updates[agent_id] = train_league._train_updates.get(
                            agent_id, 0) + 1

                        # use env-step for agent schedules
                        step_for_agent = agent_steps[agent_id]

                        # ensure agent.training_step() logs at the current global_step (monkeypatched wandb.log)
                        if logging_enabled and hasattr(train_league, "_wandb_step_ref"):
                            train_league._wandb_step_ref["step"] = int(
                                global_step)

                        if config.replay_buffer.buffer_name == "PRIORITIZED":
                            batch, idxs, weights = replay_buffer.sample_batch(
                                batch_size=config.batch_size)
                            loss, td_errors = agent.training_step(
                                batch=batch,
                                step=step_for_agent,
                                weights=weights,
                            )
                            replay_buffer.update_priorities(
                                idxs=idxs, td_errors=td_errors)
                        else:
                            batch = replay_buffer.sample_batch(
                                batch_size=config.batch_size)
                            loss, _ = agent.training_step(
                                batch=batch,
                                step=step_for_agent,
                            )

                    # optional: restore to episode step
                    if logging_enabled and hasattr(train_league, "_wandb_step_ref"):
                        train_league._wandb_step_ref["step"] = int(global_step)

                if _is_loggable_role(role_name) and loss is not None:
                    train_log = {
                        f"{role_name}/loss": loss,
                        f"{role_name}/train_steps_per_episode": num_train_steps,
                    }
                    # Log risk-sensitivity metrics for distributional agents
                    if hasattr(agent, "_effective_risk_param"):
                        train_log["risk/param_effective"] = agent._effective_risk_param()
                        train_log["risk/weights_entropy"] = agent._debug_risk_weights_entropy()
                        train_log["risk/train_steps"] = agent._risk_train_steps

                    _wandb_log(
                        train_log,
                        step=global_step,
                        total_steps=total_steps,
                        main_steps=agent_steps[main_agent_id],
                    )

            # Check for MainExploiter reset
            if worker.check_exploiter_reset():
                logging.info(
                    f"Resetting MainExploiter {agent_id} to main agent weights")
                main_agent = orchestrator.get_opponent_pool().get_opponent(main_agent_id)
                # Optional: snapshot exploiter before reset so MAIN can train against the frozen exploit later
                if getattr(config, "main_exploiter_snapshot_on_reset", False):
                    try:
                        orchestrator.snapshot(agent_id)
                        logging.info(
                            f"[LEAGUE] Snapshot taken for MAIN_EXPLOITER {agent_id} before reset")
                        _wandb_log(
                            {"snapshots/count": len(
                                orchestrator.get_opponent_pool().get_agent_ids())},
                            step=global_step,
                            total_steps=total_steps,
                            main_steps=agent_steps[main_agent_id],
                        )
                    except Exception as e:
                        logging.warning(
                            f"[LEAGUE] Failed to snapshot MAIN_EXPLOITER {agent_id} before reset: {e}")
                agent.copy_weights_from(main_agent)
                # PPO: Clear on-policy rollout buffer after exploiter reset
                if config.agent.agent_mode.upper() == "PPO" and rollout_buffers is not None:
                    rb = rollout_buffers.get(agent_id)
                    if rb is not None:
                        rb.reset()
                # Clear stale replay data collected under old policy to avoid
                # distribution shift that destabilises the freshly-reset network
                replay_buffer = replay_buffers.get(agent_id)
                if replay_buffer is not None:
                    replay_buffer.clear()
                    logging.info(
                        f"Cleared replay buffer for agent {agent_id} after exploiter reset")
                # Reset the reward normalizer so running stats don't carry over
                agent._reward_normalizer = RunningRewardNormalizer()
                worker.reset_exploiter_stats()
                # Update evaluator with new exploiter weights
                if evaluator is not None:
                    evaluator.update_exploiter(agent)

        # Use consistent step axis for eval/checkpoint/logging
        global_step = agent_steps[main_agent_id] if config.timesteps_main_only else total_steps
        # === EVALUATION & CHECKPOINTING (outside worker loop, only for main agent) ===
        # Track last eval/checkpoint steps to ensure we don't miss any
        if not hasattr(train_league, "_last_eval_step"):
            train_league._last_eval_step = 0
            train_league._last_checkpoint_step = 0

        # Periodic evaluation of main agent against baselines (step-based)
        if evaluator is not None and global_step - train_league._last_eval_step >= config.eval_frequency and global_step > config.warmup_steps:
            train_league._last_eval_step = global_step
            logging.info(
                f"Running baseline evaluation at step {global_step}...")
            main_agent = orchestrator.get_opponent_pool().get_opponent(main_agent_id)
            eval_metrics = evaluator.evaluate_all(main_agent, step=global_step)

            # Log entropy diagnostics alongside eval metrics (SAC only)
            if hasattr(main_agent, "get_entropy_diagnostics"):
                entropy_diag = main_agent.get_entropy_diagnostics()
                for key, value in entropy_diag.items():
                    eval_metrics[f"eval/entropy/{key}"] = value

            if logging_enabled:
                _wandb_log(eval_metrics, step=global_step,
                           total_steps=total_steps, main_steps=agent_steps[main_agent_id])

            # Track best model based on strong opponent win rate
            strong_win_rate = eval_metrics.get("eval/strong/win_rate", 0.0)
            logging.info(
                f"Eval: weak={eval_metrics.get('eval/weak/win_rate', 0):.2%}, strong={strong_win_rate:.2%}")

        # Save checkpoint independently (step-based)
        if global_step - train_league._last_checkpoint_step >= config.checkpoint_frequency and global_step > config.warmup_steps and logging_enabled:
            train_league._last_checkpoint_step = global_step
            main_agent = orchestrator.get_opponent_pool().get_opponent(main_agent_id)
            logging.info(f"Saving checkpoint at step {global_step}...")
            main_agent.save_checkpoint_without_eval(
                artifact_name=f"{config.agent.agent_mode}_main_agent",
                step=global_step,
                avg_eval_reward=0.0,
                avg_eval_win_ratio=0.0,
            )

        # Log league statistics periodically (every 100 episodes)
        if not hasattr(train_league, "_next_elo_log_ep"):
            train_league._next_elo_log_ep = 100

        if total_episodes >= train_league._next_elo_log_ep:
            train_league._next_elo_log_ep += 100

            elo_scores = {}
            for aid in orchestrator.get_opponent_pool().get_agent_ids():
                if aid == main_agent_id:
                    elo_scores["elo/main_agent"] = orchestrator.get_matchmaker(
                    ).get_elo_scorer().get_elo_score(aid)
                elif main_exploiter_id is not None and aid == main_exploiter_id:
                    elo_scores["elo/main_exploiter"] = orchestrator.get_matchmaker(
                    ).get_elo_scorer().get_elo_score(aid)
                elif league_exploiter_id is not None and aid == league_exploiter_id:
                    elo_scores["elo/league_exploiter"] = orchestrator.get_matchmaker(
                    ).get_elo_scorer().get_elo_score(aid)
                else:
                    elo_scores[f"elo/agent_{aid}"] = orchestrator.get_matchmaker(
                    ).get_elo_scorer().get_elo_score(aid)

            if logging_enabled:
                _wandb_log(elo_scores, step=global_step, total_steps=total_steps,
                           main_steps=agent_steps[main_agent_id])

    # PPO FLUSH: update on remaining partial rollout
    if config.agent.agent_mode.upper() == "PPO" and rollout_buffers is not None:
        for worker in all_workers:
            agent_id = worker.get_role().agent_id
            rb = rollout_buffers.get(agent_id)
            if rb is None:
                continue

            if rb.size() <= 0:
                continue

            agent = orchestrator.get_opponent_pool().get_opponent(agent_id)

            terminated = bool(last_bootstrap_terminated.get(agent_id, False))
            last_obs = last_bootstrap_obs.get(agent_id, None)

            if terminated or last_obs is None:
                last_value = 0.0
            else:
                last_value = float(np.asarray(
                    agent.get_value(last_obs)).reshape(-1)[0])

            rb.compute_returns_and_advantages(last_value=last_value)

            flush_size = rb.size()

            metrics = {}
            for epoch in range(int(agent.ppo_epochs)):
                stop_early = False
                for mb in rb.minibatches(int(agent.minibatch_size)):
                    metrics = agent.training_step_rollout(mb, step=global_step)
                    if agent.target_kl is not None:
                        if metrics.get("approx_kl", 0.0) > 2.0 * float(agent.target_kl):
                            stop_early = True
                            break
                if stop_early:
                    break

            rb.reset()

            role_name = worker.get_role().role.name.lower()
            if logging_enabled and _is_loggable_role(role_name):
                _wandb_log(
                    {
                        f"{role_name}/ppo_flush": 1,
                        f"{role_name}/ppo_flush_size": flush_size,
                        f"{role_name}/loss_policy": metrics.get("loss_policy", 0.0),
                        f"{role_name}/loss_value": metrics.get("loss_value", 0.0),
                        f"{role_name}/approx_kl": metrics.get("approx_kl", 0.0),
                    },
                    step=global_step,
                )

    logging.info(
        f"Training completed after {total_steps} steps and {total_episodes} episodes")


def _train_worker_league(
    rank: int,
    config: LeagueTrainingConfig,
    global_network: TD3Agent,
    state_shape: tuple,
    action_dim: int,
) -> None:
    """Instatiate training for each worker."""
    rank_0_worker = rank == 0

    if rank_0_worker and ENABLE_WANDB_LOGGING:  # only worker 0 logs
        wandb.init(
            project=PROJECT_NAME,
            entity=ENTITY_NAME,
            config=vars(config),
            mode=ENABLE_WANDB_LOGGING,
            job_type="training",
            reinit=True,
            settings=wandb.Settings(init_timeout=120),
        )
        wandb.config.update(vars(config))
    else:
        # disable logging for other workers
        os.environ["WANDB_MODE"] = "disabled"

    # Initialize league components for each worker separately
    opponent_pool = OpponentPool(max_pool_size=config.opponent_pool_size)
    payoff_matrix = PayOffMatrix(opponent_pool_size=config.opponent_pool_size)
    elo_scorer = EloScorer(initial_elo=config.initial_elo,
                           k_factor=config.k_factor)
    matchmaker = ClassicMatchmaker(
        main_agent_id=config.main_agent_id,
        payoff_matrix=payoff_matrix,
        scorer=elo_scorer,
        epsilon_pfsp=config.pfsp_epsilon,
    )
    orchestrator = Orchestrator(
        opponent_pool=opponent_pool, matchmaker=matchmaker)

    # Add built-in BasicOpponent (weak & strong) to the pool
    # These agents are marked as never_delete and will always remain in the pool
    logging.info("Adding fixed baseline opponents (weak & strong) to pool...")
    weak_opponent = BasicOpponentWrapper(weak=True, name="weak")
    weak_id, _ = opponent_pool.add_agent(weak_opponent, never_delete=True)
    payoff_matrix.add_agent(weak_id)
    elo_scorer.add_agent(weak_id)
    logging.info(
        f"  Weak opponent added with ID {weak_id} (never_delete=True)")

    strong_opponent = BasicOpponentWrapper(weak=False, name="strong")
    strong_id, _ = opponent_pool.add_agent(strong_opponent, never_delete=True)
    payoff_matrix.add_agent(strong_id)
    elo_scorer.add_agent(strong_id)
    logging.info(
        f"  Strong opponent added with ID {strong_id} (never_delete=True)")

    # Optional: baseline mix (MAIN only)
    if hasattr(config, "main_baseline_mix"):
        matchmaker.set_main_baseline_mix(
            enabled=config.main_baseline_mix,
            weak_id=weak_id,
            strong_id=strong_id,
            weak_pct=config.main_baseline_weak_pct,
            strong_pct=config.main_baseline_strong_pct,
        )

    if hasattr(config, "main_bandpass_sampling"):
        matchmaker.set_main_bandpass_sampling(
            enabled=config.main_bandpass_sampling,
            low=config.main_bandpass_low,
            high=config.main_bandpass_high,
            alpha=config.main_bandpass_alpha,
        )

    # Setup the Hockey environment for two-player league play
    # Direct interaction to ignore OrderEnforcing wrapper
    EnvCls = HockeyEnv_BasicOpponent
    train_env_main = EnvCls()

    # Initialize Main Agent
    main_agent = ATD3Agent(
        agent_config=config.agent,
        state_dim=state_shape,
        action_dim=(action_dim,),
        train_env=train_env_main,
        eval_env=None,
        global_network=global_network,
        logging_enabled=rank_0_worker,
    )

    # Add main agent to pool and matchmaking systems
    # never_delete=True prevents the training agent from being pruned when the pool is full
    main_agent_id, _ = opponent_pool.add_agent(main_agent, never_delete=True)
    payoff_matrix.add_agent(main_agent_id)
    elo_scorer.add_agent(main_agent_id)
    matchmaker.set_main_agent_id(main_agent_id)

    # Create role for main agent
    snapshot_interval = config.main_agent_snapshot_frequency
    if config.disable_snapshots:
        snapshot_interval = 10**12
    main_role = MainAgentRole(agent_id=main_agent_id,
                              snapshot_interval=snapshot_interval)
    main_worker = LeagueWorker(
        env=train_env_main,
        orchestrator=orchestrator,
        role=main_role,
        action_repeats=config.action_repeats,
    )

    # Initialize exploiter agents
    exploiter_workers = []
    main_exploiter = None
    main_exploiter_id: Optional[int] = None
    league_exploiter_id: Optional[int] = None

    # Main Exploiter - focuses on finding weaknesses in the main agent
    if not config.enable_main_exploiter:
        logging.info(
            "Main Exploiter disabled (use --enable_main_exploiter or --enable_exploiters to enable).")
    else:
        logging.info("Initializing Main Exploiter...")
        exploiter_env = EnvCls()
        main_exploiter = ATD3Agent(
            agent_config=config.agent,
            state_dim=state_shape,
            action_dim=(action_dim,),
            train_env=exploiter_env,
            eval_env=None,
            global_network=global_network,
            logging_enabled=False,
        )
        # Start with main agent's weights
        main_exploiter.copy_weights_from(main_agent)

        me_id, _ = opponent_pool.add_agent(main_exploiter, never_delete=True)
        payoff_matrix.add_agent(me_id)
        elo_scorer.add_agent(me_id)
        main_exploiter_id = me_id
        me_role = MainExploiterRole(
            agent_id=me_id,
            reset_win_rate_threshold=config.main_exploiter_reset_win_rate_threshold,
            min_games_before_reset=config.main_exploiter_min_games_before_reset,
        )
        me_worker = LeagueWorker(
            env=exploiter_env,
            orchestrator=orchestrator,
            role=me_role,
            action_repeats=config.action_repeats,
        )
        exploiter_workers.append(me_worker)

    # League Exploiter - targets the entire historical league
    if not config.enable_league_exploiter:
        logging.info(
            "League Exploiter disabled (use --enable_league_exploiter or --enable_exploiters to enable).")
    else:
        logging.info("Initializing League Exploiter...")
        le_env = EnvCls()
        league_exploiter = ATD3Agent(
            agent_config=config.agent,
            state_dim=state_shape,
            action_dim=(action_dim,),
            train_env=le_env,
            eval_env=None,
            global_network=global_network,
            logging_enabled=False,
        )
        # Start with main agent's weights
        league_exploiter.copy_weights_from(main_agent)

        le_id, _ = opponent_pool.add_agent(league_exploiter, never_delete=True)
        payoff_matrix.add_agent(le_id)
        elo_scorer.add_agent(le_id)
        league_exploiter_id = le_id

        le_role = LeagueExploiterRole(
            agent_id=le_id,
            snapshot_win_rate_threshold=config.league_exploiter_snapshot_win_rate_threshold,
            min_games_before_snapshot=config.league_exploiter_min_games_before_snapshot,
        )
        le_worker = LeagueWorker(
            env=le_env,
            orchestrator=orchestrator,
            role=le_role,
            action_repeats=config.action_repeats,
        )
        exploiter_workers.append(le_worker)

    # Initialize League Evaluator with built-in baselines (Hockey-One-v0) for rank 0 worker
    logging.info("Initializing League Evaluator with weak/strong baselines...")
    evaluator: Optional[LeagueEvaluator] = None
    if rank_0_worker:
        evaluator = LeagueEvaluator(
            num_episodes_per_opponent=config.eval_episodes,
            include_exploiter=main_exploiter is not None,
            exploiter=main_exploiter,
        )
        logging.info("League Evaluator initialized.")

    # Initialize replay buffers (one per training agent)
    logging.info(
        f"Initializing replay buffers: {config.replay_buffer.buffer_name}")
    replay_buffers: dict[int, AbstractReplayBuffer] = {
        main_agent_id: init_replay_buffer(config.replay_buffer),
    }
    if main_exploiter_id is not None:
        replay_buffers[main_exploiter_id] = init_replay_buffer(
            config.replay_buffer)
    if league_exploiter_id is not None:
        replay_buffers[league_exploiter_id] = init_replay_buffer(
            config.replay_buffer)

    # Start training
    try:
        train_league(
            orchestrator=orchestrator,
            main_worker=main_worker,
            exploiter_workers=exploiter_workers,
            main_agent_id=main_agent_id,
            main_exploiter_id=main_exploiter_id,
            league_exploiter_id=league_exploiter_id,
            config=config,
            replay_buffers=replay_buffers,
            rollout_buffers=None,
            evaluator=evaluator,
            logging_enabled=rank_0_worker,
        )
    finally:
        main_worker.close()
        for w in exploiter_workers:
            w.close()
        if evaluator is not None:
            evaluator.close()
    if rank_0_worker and ENABLE_WANDB_LOGGING:
        wandb.finish()


def main() -> None:
    """Entry point for league-based training."""
    config = LeagueCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)

    for key, value in vars(config).items():
        logging.info(f"{key:<15}: {value!s:>10}")

    # Calculate minimum pool size needed
    min_opponent_pool_size = 3  # weak, strong, main agent
    if config.enable_main_exploiter:
        min_opponent_pool_size += 1
    if config.enable_league_exploiter:
        min_opponent_pool_size += 1
    if config.opponent_pool_size < min_opponent_pool_size:
        raise ValueError(
            f"Argument opponent_pool_size ({config.opponent_pool_size}) must be at least {min_opponent_pool_size}.")

    # Setup the Hockey environment for two-player league play
    # Direct interaction to ignore OrderEnforcing wrapper
    EnvCls = HockeyEnv_BasicOpponent
    train_env = EnvCls()
    state_shape = train_env.observation_space.shape
    # Each agent controls ONE player with 4D actions (fx, fy, torque, shoot).
    # The 8D combined action for env.step() is constructed by LeagueWorker
    # via np.hstack([action_player1, action_player2]).
    action_dim = 4
    logging.info(
        f"State space shape: {state_shape} | Action space dimension: {action_dim}")

    if config.agent.agent_mode == "A_TD3":
        logging.info(f"Starting A-TD3 with {config.num_workers} workers.")
        train_env.close()

        global_network = init_agent(
            agent_config=config.agent,
            state_dim=state_shape,
            action_dim=(action_dim,),
            train_env=None,
            eval_env=None,
        )
        for netw in global_network.networks.values():
            netw.share_memory()  # shared global network

        # create local workers
        mp.set_start_method("spawn", force=True)
        processes = []
        for rank in range(config.num_workers):
            p = mp.Process(
                target=_train_worker_league,
                args=(rank, config, global_network, state_shape, action_dim),
            )
            p.start()
            processes.append(p)
        for p in processes:
            p.join()

        # global network for final evaluation
        logging.info(
            "Training completed. Run final evaluation with global network.")
        eval_env = EnvCls()
        if hasattr(global_network, "_eval_env"):
            global_network._eval_env = eval_env

        # Initialize League Evaluator with built-in baselines (Hockey-One-v0)
        logging.info(
            "Initializing League Evaluator with weak/strong baselines...")
        evaluator = LeagueEvaluator(
            num_episodes_per_opponent=config.eval_episodes,
            include_exploiter=False,
            exploiter=None,
        )
        eval_metrics = evaluator.evaluate_all(
            global_network, step=config.timesteps)
        evaluator.close()
        eval_env.close()
        if ENABLE_WANDB_LOGGING:
            wandb.init(
                project=PROJECT_NAME,
                entity=ENTITY_NAME,
                config=vars(config),
                job_type="evaluation",
            )
            wandb.log(eval_metrics, step=int(config.timesteps))
            wandb.finish()
        # Track best model based on strong opponent win rate
        strong_win_rate = eval_metrics.get("eval/strong/win_rate", 0.0)
        logging.info(
            f"Eval: weak={eval_metrics.get('eval/weak/win_rate', 0):.2%}, strong={strong_win_rate:.2%}")
        return

    else:
        # Store CLI config as run config
        wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME,
                   mode=ENABLE_WANDB_LOGGING)
        wandb.config.update(vars(config))

        # Initialize league components
        opponent_pool = OpponentPool(max_pool_size=config.opponent_pool_size)
        payoff_matrix = PayOffMatrix(
            opponent_pool_size=config.opponent_pool_size)
        elo_scorer = EloScorer(
            initial_elo=config.initial_elo, k_factor=config.k_factor)
        matchmaker = ClassicMatchmaker(
            main_agent_id=config.main_agent_id,
            payoff_matrix=payoff_matrix,
            scorer=elo_scorer,
            epsilon_pfsp=config.pfsp_epsilon,
        )
        orchestrator = Orchestrator(
            opponent_pool=opponent_pool,
            matchmaker=matchmaker,
        )
        # Add built-in BasicOpponent (weak & strong) to the pool
        # These agents are marked as never_delete and will always remain in the pool
        logging.info(
            "Adding fixed baseline opponents (weak & strong) to pool...")
        weak_opponent = BasicOpponentWrapper(weak=True, name="weak")
        weak_id, _ = opponent_pool.add_agent(weak_opponent, never_delete=True)
        payoff_matrix.add_agent(weak_id)
        elo_scorer.add_agent(weak_id)
        logging.info(
            f"Weak opponent added with ID {weak_id} (never_delete=True)")

        strong_opponent = BasicOpponentWrapper(weak=False, name="strong")
        strong_id, _ = opponent_pool.add_agent(
            strong_opponent, never_delete=True)
        payoff_matrix.add_agent(strong_id)
        elo_scorer.add_agent(strong_id)
        logging.info(
            f"Strong opponent added with ID {strong_id} (never_delete=True)")

        # Initialize Main Agent
        logging.info("Initializing Main Agent...")
        main_agent = init_agent(
            agent_config=config.agent,
            state_dim=state_shape,
            action_dim=(action_dim,),
            train_env=train_env,
            eval_env=None,
        )

        # Add main agent to pool and matchmaking systems
        # never_delete=True prevents the training agent from being pruned when the pool is full
        main_agent_id, _ = opponent_pool.add_agent(
            main_agent, never_delete=True)
        payoff_matrix.add_agent(main_agent_id)
        elo_scorer.add_agent(main_agent_id)
        matchmaker.set_main_agent_id(main_agent_id)

        # Create role for main agent
        snapshot_interval = config.main_agent_snapshot_frequency
        if config.disable_snapshots:
            snapshot_interval = 10**12
        main_role = MainAgentRole(
            agent_id=main_agent_id, snapshot_interval=snapshot_interval)
        main_worker = LeagueWorker(
            env=train_env,
            orchestrator=orchestrator,
            role=main_role,
            action_repeats=config.action_repeats,
        )

        # Initialize exploiter agents
        exploiter_workers = []
        main_exploiter = None
        main_exploiter_id: Optional[int] = None
        league_exploiter_id: Optional[int] = None

        # Main Exploiter - focuses on finding weaknesses in the main agent
        if not config.enable_main_exploiter:
            logging.info(
                "Main Exploiter disabled (use --enable_main_exploiter or --enable_exploiters to enable).")
        else:
            logging.info("Initializing Main Exploiter...")
            exploiter_env = EnvCls()
            main_exploiter = init_agent(
                agent_config=config.agent,
                state_dim=state_shape,
                action_dim=(action_dim,),
                train_env=exploiter_env,
                eval_env=None,
            )
            # Start with main agent's weights
            main_exploiter.copy_weights_from(main_agent)

            me_id, _ = opponent_pool.add_agent(
                main_exploiter, never_delete=True)
            payoff_matrix.add_agent(me_id)
            elo_scorer.add_agent(me_id)
            main_exploiter_id = me_id

            me_role = MainExploiterRole(
                agent_id=me_id,
                reset_win_rate_threshold=config.main_exploiter_reset_win_rate_threshold,
                min_games_before_reset=config.main_exploiter_min_games_before_reset,
            )
            me_worker = LeagueWorker(
                env=exploiter_env,
                orchestrator=orchestrator,
                role=me_role,
                action_repeats=config.action_repeats,
            )
            exploiter_workers.append(me_worker)

        # League Exploiter - targets the entire historical league
        if not config.enable_league_exploiter:
            logging.info(
                "League Exploiter disabled (use --enable_league_exploiter or --enable_exploiters to enable).")
        else:
            logging.info("Initializing League Exploiter...")
            le_env = EnvCls()
            league_exploiter = init_agent(
                agent_config=config.agent,
                state_dim=state_shape,
                action_dim=(action_dim,),
                train_env=le_env,
                eval_env=None,
            )
            # Start with main agent's weights
            league_exploiter.copy_weights_from(main_agent)

            le_id, _ = opponent_pool.add_agent(
                league_exploiter, never_delete=True)
            payoff_matrix.add_agent(le_id)
            elo_scorer.add_agent(le_id)
            league_exploiter_id = le_id

            le_role = LeagueExploiterRole(
                agent_id=le_id,
                snapshot_win_rate_threshold=config.league_exploiter_snapshot_win_rate_threshold,
                min_games_before_snapshot=config.league_exploiter_min_games_before_snapshot,
            )
            le_worker = LeagueWorker(
                env=le_env,
                orchestrator=orchestrator,
                role=le_role,
                action_repeats=config.action_repeats,
            )
            exploiter_workers.append(le_worker)

        logging.info(
            f"League initialized with {len(opponent_pool.get_agent_ids())} agents")

        # Initialize League Evaluator with built-in baselines (Hockey-One-v0)
        logging.info(
            "Initializing League Evaluator with weak/strong baselines...")
        evaluator = LeagueEvaluator(
            num_episodes_per_opponent=config.eval_episodes,
            include_exploiter=main_exploiter is not None,
            exploiter=main_exploiter,
        )
        logging.info("League Evaluator initialized.")

        # Initialize replay buffers OR rollout buffers (one per training agent)
        replay_buffers: dict[int, AbstractReplayBuffer] = {}
        rollout_buffers: dict[int, object] = {}

        if config.agent.agent_mode.upper() == "PPO":
            assert config.rollout_buffer is not None, "PPO requires rollout buffer config."
            logging.info(
                f"Initializing rollout buffers: {config.rollout_buffer.buffer_name}")

            rollout_buffers[main_agent_id] = init_rollout_buffer(
                config=config.rollout_buffer,
                obs_shape=state_shape,
                act_dim=action_dim,
                device=main_agent.device,
            )
            if main_exploiter_id is not None:
                rollout_buffers[main_exploiter_id] = init_rollout_buffer(
                    config=config.rollout_buffer,
                    obs_shape=state_shape,
                    act_dim=action_dim,
                    device=main_exploiter.device,
                )
            if league_exploiter_id is not None:
                rollout_buffers[league_exploiter_id] = init_rollout_buffer(
                    config=config.rollout_buffer,
                    obs_shape=state_shape,
                    act_dim=action_dim,
                    device=league_exploiter.device,
                )
        else:
            # Initialize replay buffers (one per training agent)
            logging.info(
                f"Initializing replay buffers: {config.replay_buffer.buffer_name}")
            replay_buffers = {
                main_agent_id: init_replay_buffer(config.replay_buffer),
            }
            if main_exploiter_id is not None:
                replay_buffers[main_exploiter_id] = init_replay_buffer(
                    config.replay_buffer)
            if league_exploiter_id is not None:
                replay_buffers[league_exploiter_id] = init_replay_buffer(
                    config.replay_buffer)

        # Start training
        try:
            train_league(
                orchestrator=orchestrator,
                main_worker=main_worker,
                exploiter_workers=exploiter_workers,
                main_agent_id=main_agent_id,
                main_exploiter_id=main_exploiter_id,
                league_exploiter_id=league_exploiter_id,
                config=config,
                replay_buffers=replay_buffers,
                rollout_buffers=rollout_buffers if rollout_buffers else None,
                evaluator=evaluator,
                logging_enabled=True,
            )
        finally:
            # Cleanup
            main_worker.close()
            for worker in exploiter_workers:
                worker.close()
            evaluator.close()
            train_env.close()
            wandb.finish()


if __name__ == "__main__":
    # with wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING):
    main()
