"""
@fileoverview Main entry point for training a league of agents.
@description This script sets up the league orchestrator, opponent pool,
matchmaker, and agents, and starts the training process using AlphaStar-inspired
population-based training with PFSP (Prioritized Fictitious Self-Play).
"""

import logging
from typing import Optional

from hockey.hockey_env import HockeyEnv
import gymnasium as gym
import wandb

from agents import init_agent
from league import MainAgentRole, MainExploiterRole, LeagueExploiterRole
from league.orchestrator import Orchestrator, LeagueWorker
from league.opponent_pool import OpponentPool
from league.matchmaking import ClassicMatchmaker, PayOffMatrix, EloScorer
from league.evaluation import LeagueEvaluator
from opponents.basic_opponent_wrapper import BasicOpponentWrapper
from replay_buffer import init_replay_buffer
from utils import LeagueCLIParser, setup_logger
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, PROJECT_NAME
from configs import LeagueTrainingConfig
from replay_buffer import AbstractReplayBuffer


def _is_loggable_role(role_name: str) -> bool:
    """Return True if role should create W&B dashboard entries."""
    return role_name in {"main_agent", "main_exploiter", "league_exploiter"}


def train_league(
    orchestrator: Orchestrator,
    main_worker: LeagueWorker,
    exploiter_workers: list[LeagueWorker],
    main_agent_id: int,
    main_exploiter_id: Optional[int],
    league_exploiter_id: Optional[int],
    config: LeagueTrainingConfig,
    replay_buffers: dict[int, AbstractReplayBuffer],
    evaluator: Optional[LeagueEvaluator] = None,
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
    """

    logging.info("Starting league training loop...")

    total_episodes = 0
    total_steps = 0
    all_workers = [main_worker, *exploiter_workers]
    agent_steps = {worker.get_role().agent_id: 0 for worker in all_workers}

    while total_steps < config.timesteps:
        # Run episodes for all workers
        for worker in all_workers:
            agent_id = worker.get_role().agent_id
            agent = orchestrator.get_opponent_pool().get_opponent(agent_id)
            replay_buffer = replay_buffers.get(agent_id)
            if replay_buffer is None:
                raise ValueError(f"Missing replay buffer for agent_id={agent_id}. Expected one buffer per training agent.")

            # Run an episode
            result = worker.run_episode(agent_id=agent_id)

            # Add transitions to replay buffer
            for transition in result["transitions"]:
                replay_buffer.add_experience(
                    state=transition.state,
                    action=transition.action,
                    reward=transition.reward,
                    next_state=transition.next_state,
                    done=transition.done,
                )

            total_steps += result["steps"]
            agent_steps[agent_id] += result["steps"]
            total_episodes += 1

            # Log episode results
            logging.info(
                f"Episode {total_episodes} | Agent {agent_id} ({worker.get_role().role.name}) | "
                f"Steps: {result['steps']} | Score: {result['score_main']:.2f} vs {result['score_opponent']:.2f} | "
                f"Opponent: {result['opponent_id']}"
            )

            # WandB logging - only for main agent and exploiters (avoid extra dashboards)
            # main_agent, main_exploiter, league_exploiter
            role_name = worker.get_role().role.name.lower()
            if _is_loggable_role(role_name):
                wandb.log(
                    {
                        f"{role_name}/episode_score": result["score_main"],
                        f"{role_name}/opponent_score": result["score_opponent"],
                        f"{role_name}/episode_steps": result["steps"],
                        f"{role_name}/win_rate": worker.get_role().win_rate,
                    },
                    step=total_steps,
                )

            if result["snapshot_taken"]:
                logging.info(f"Snapshot taken for agent {agent_id}")
                wandb.log({"snapshots/count": len(orchestrator.get_opponent_pool().get_agent_ids())}, step=total_steps)

            # Training steps per agent - UTD ratio controls gradient updates per env step.
            # UTD=4 means 4 gradient updates per env step (e.g. 500 updates for a 125-step episode).
            # Higher UTD is more sample-efficient and critical for SAC with LayerNorm.
            train_prefix = f"train_{role_name}"  # e.g. train_main_agent, train_main_exploiter
            if agent_steps[agent_id] > config.warmup_steps:
                num_train_steps = max(1, result["steps"] * config.utd_ratio)
                for _ in range(num_train_steps):
                    if config.replay_buffer.buffer_name == "PRIORITIZED":
                        batch, idxs, weights = replay_buffer.sample_batch(batch_size=config.batch_size)
                        loss, td_errors = agent.training_step(
                            batch=batch,
                            step=agent_steps[agent_id],
                            weights=weights,
                            log_prefix=train_prefix,
                        )
                        replay_buffer.update_priorities(
                            idxs=idxs,
                            td_errors=td_errors,
                        )
                    else:
                        batch = replay_buffer.sample_batch(batch_size=config.batch_size)
                        loss, _ = agent.training_step(
                            batch=batch,
                            step=agent_steps[agent_id],
                            log_prefix=train_prefix,
                        )

                if _is_loggable_role(role_name):
                    wandb.log(
                        {
                            f"{role_name}/loss": loss,
                            f"{role_name}/train_steps_per_episode": num_train_steps,
                        },
                        step=total_steps,
                    )

            # Check for MainExploiter reset
            if worker.check_exploiter_reset():
                logging.info(f"Resetting MainExploiter {agent_id} to main agent weights")
                main_agent = orchestrator.get_opponent_pool().get_opponent(main_agent_id)
                agent.copy_weights_from(main_agent)
                # Clear stale replay data collected under old policy to avoid
                # distribution shift that destabilises the freshly-reset network
                replay_buffer = replay_buffers.get(agent_id)
                if replay_buffer is not None:
                    replay_buffer.clear()
                    logging.info(f"Cleared replay buffer for agent {agent_id} after exploiter reset")
                worker.reset_exploiter_stats()
                # Update evaluator with new exploiter weights
                if evaluator is not None:
                    evaluator.update_exploiter(agent)

        # === EVALUATION & CHECKPOINTING (outside worker loop, only for main agent) ===
        # Track last eval/checkpoint steps to ensure we don't miss any
        if not hasattr(train_league, "_last_eval_step"):
            train_league._last_eval_step = 0
            train_league._last_checkpoint_step = 0

        # Periodic evaluation of main agent against baselines (step-based)
        if evaluator is not None and total_steps - train_league._last_eval_step >= config.eval_frequency and total_steps > config.warmup_steps:
            train_league._last_eval_step = total_steps
            logging.info(f"Running baseline evaluation at step {total_steps}...")
            main_agent = orchestrator.get_opponent_pool().get_opponent(main_agent_id)
            eval_metrics = evaluator.evaluate_all(main_agent, step=total_steps)

            # Log entropy diagnostics alongside eval metrics (SAC only)
            if hasattr(main_agent, "get_entropy_diagnostics"):
                entropy_diag = main_agent.get_entropy_diagnostics()
                for key, value in entropy_diag.items():
                    eval_metrics[f"eval/entropy/{key}"] = value

            wandb.log(eval_metrics, step=total_steps)

            # Track best model based on strong opponent win rate
            strong_win_rate = eval_metrics.get("eval/strong/win_rate", 0.0)
            logging.info(f"Eval: weak={eval_metrics.get('eval/weak/win_rate', 0):.2%}, " f"strong={strong_win_rate:.2%}")

        # Save checkpoint independently (step-based)
        if total_steps - train_league._last_checkpoint_step >= config.checkpoint_frequency and total_steps > config.warmup_steps:
            train_league._last_checkpoint_step = total_steps
            main_agent = orchestrator.get_opponent_pool().get_opponent(main_agent_id)
            logging.info(f"Saving checkpoint at step {total_steps}...")
            main_agent.save_checkpoint_without_eval(
                artifact_name=f"{config.agent.agent_mode}_main_agent",
                step=total_steps,
                avg_eval_reward=0.0,
                avg_eval_win_ratio=0.0,
            )

        # Log league statistics periodically
        if total_episodes % 100 == 0:
            elo_scores = {}
            for aid in orchestrator.get_opponent_pool().get_agent_ids():
                if aid == main_agent_id:
                    elo_scores["elo/main_agent"] = orchestrator.get_matchmaker().get_elo_scorer().get_elo_score(aid)
                elif main_exploiter_id is not None and aid == main_exploiter_id:
                    elo_scores["elo/main_exploiter"] = orchestrator.get_matchmaker().get_elo_scorer().get_elo_score(aid)
                elif league_exploiter_id is not None and aid == league_exploiter_id:
                    elo_scores["elo/league_exploiter"] = orchestrator.get_matchmaker().get_elo_scorer().get_elo_score(aid)
                else:
                    elo_scores[f"elo/agent_{aid}"] = orchestrator.get_matchmaker().get_elo_scorer().get_elo_score(aid)

            wandb.log(elo_scores, step=total_steps)

    logging.info(f"Training completed after {total_steps} steps and {total_episodes} episodes")


def main() -> None:
    """Entry point for league-based training."""
    config = LeagueCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)

    # Store CLI config as run config
    wandb.config.update(vars(config))

    for key, value in vars(config).items():
        logging.info(f"{key:<15}: {value!s:>10}")

    # === DEPLOYMENT VERIFICATION ===
    # Log critical hyperparameters explicitly so we can verify in the SLURM
    # output that the intended values are actually being used at runtime.
    # This catches Singularity container caching or config loading bugs.
    logging.info("=" * 60)
    logging.info("DEPLOYMENT VERIFICATION - Critical Hyperparameters:")
    logging.info(f"  gamma           = {config.agent.gamma}")
    logging.info(f"  tau             = {config.agent.tau}")
    logging.info(f"  q_value_clip    = {config.agent.q_value_clip}")
    logging.info(f"  reward_scale    = {config.agent.reward_scale}")
    logging.info(f"  policy_lr       = {config.agent.policy_lr}")
    logging.info(f"  critic_lr       = {config.agent.critic_lr}")
    logging.info(f"  alpha_init      = {getattr(config.agent, 'alpha_init', 'N/A')}")
    logging.info(f"  alpha_lr        = {getattr(config.agent, 'alpha_lr', 'N/A')}")
    logging.info(f"  auto_alpha      = {getattr(config.agent, 'auto_alpha', 'N/A')}")
    logging.info(f"  hidden_sizes    = {config.agent.hidden_sizes}")
    logging.info(f"  grad_clip_norm  = {config.agent.grad_clip_norm}")
    logging.info(f"  warmup_steps    = {config.warmup_steps}")
    logging.info(f"  batch_size      = {config.batch_size}")
    logging.info(f"  utd_ratio       = {config.utd_ratio}")
    logging.info(f"  obs_normalizer  = {'ENABLED (RunningMeanStd)' if getattr(config.agent, 'normalize_observations', False) else 'DISABLED (relying on LayerNorm)'}")
    logging.info(f"  alpha_clamp     = [-5.0, 2.0]")
    logging.info(f"  layernorm       = ENABLED (actor + critic)")
    logging.info("=" * 60)

    # Calculate minimum pool size needed
    min_pool_size = 3  # weak + strong + main_agent
    if config.enable_main_exploiter:
        min_pool_size += 1
    if config.enable_league_exploiter:
        min_pool_size += 1

    if config.opponent_pool_size < min_pool_size:
        raise ValueError(f"opponent_pool_size ({config.opponent_pool_size}) must be >= {min_pool_size} for the current configuration.")

    # Initialize league components
    opponent_pool = OpponentPool(max_pool_size=config.opponent_pool_size)
    payoff_matrix = PayOffMatrix(opponent_pool_size=config.opponent_pool_size)

    elo_scorer = EloScorer(initial_elo=config.initial_elo, k_factor=config.k_factor)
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
    logging.info("Adding fixed baseline opponents (weak & strong) to pool...")
    weak_opponent = BasicOpponentWrapper(weak=True, name="weak")
    weak_id, _ = opponent_pool.add_agent(weak_opponent, never_delete=True)
    payoff_matrix.add_agent(weak_id)
    elo_scorer.add_agent(weak_id)
    logging.info(f"  Weak opponent added with ID {weak_id} (never_delete=True)")

    strong_opponent = BasicOpponentWrapper(weak=False, name="strong")
    strong_id, _ = opponent_pool.add_agent(strong_opponent, never_delete=True)
    payoff_matrix.add_agent(strong_id)
    elo_scorer.add_agent(strong_id)
    logging.info(f"  Strong opponent added with ID {strong_id} (never_delete=True)")

    # Setup the Hockey environment for two-player league play
    # Use raw HockeyEnv (not HockeyEnv_BasicOpponent) because LeagueWorker
    # constructs the 8D combined action itself via np.hstack([4D, 4D]).
    # Using HockeyEnv_BasicOpponent would cause it to internally append
    # another 4D action from its built-in opponent, creating a 12D action
    # where the extra dimensions are silently ignored.
    train_env = HockeyEnv()
    state_shape = train_env.observation_space.shape

    # Each agent controls ONE player with 4D actions (fx, fy, torque, shoot).
    # The 8D combined action for env.step() is constructed by LeagueWorker
    # via np.hstack([action_player1, action_player2]).
    action_dim = 4

    logging.info(f"State space shape: {state_shape} | Action space dimension: {action_dim}")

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
    main_agent_id, _ = opponent_pool.add_agent(main_agent, never_delete=True)
    payoff_matrix.add_agent(main_agent_id)
    elo_scorer.add_agent(main_agent_id)
    matchmaker.set_main_agent_id(main_agent_id)

    # Create role for main agent
    snapshot_interval = config.main_agent_snapshot_frequency
    if config.disable_snapshots:
        snapshot_interval = 10**12
    main_role = MainAgentRole(agent_id=main_agent_id, snapshot_interval=snapshot_interval)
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
        logging.info("Main Exploiter disabled (use --enable_main_exploiter or --enable_exploiters to enable).")
    else:
        logging.info("Initializing Main Exploiter...")
        exploiter_env = HockeyEnv()
        main_exploiter = init_agent(
            agent_config=config.agent,
            state_dim=state_shape,
            action_dim=(action_dim,),
            train_env=exploiter_env,
            eval_env=None,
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
        logging.info("League Exploiter disabled (use --enable_league_exploiter or --enable_exploiters to enable).")
    else:
        logging.info("Initializing League Exploiter...")
        le_env = HockeyEnv()
        league_exploiter = init_agent(
            agent_config=config.agent,
            state_dim=state_shape,
            action_dim=(action_dim,),
            train_env=le_env,
            eval_env=None,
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

    logging.info(f"League initialized with {len(opponent_pool.get_agent_ids())} agents")

    # Initialize League Evaluator with built-in baselines (Hockey-One-v0)
    logging.info("Initializing League Evaluator with weak/strong baselines...")
    evaluator = LeagueEvaluator(
        num_episodes_per_opponent=config.eval_episodes,
        include_exploiter=main_exploiter is not None,
        exploiter=main_exploiter,
    )
    logging.info("League Evaluator initialized.")

    # Initialize replay buffers (one per training agent)
    logging.info(f"Initializing replay buffers: {config.replay_buffer.buffer_name}")
    replay_buffers: dict[int, AbstractReplayBuffer] = {
        main_agent_id: init_replay_buffer(config.replay_buffer),
    }
    if main_exploiter_id is not None:
        replay_buffers[main_exploiter_id] = init_replay_buffer(config.replay_buffer)
    if league_exploiter_id is not None:
        replay_buffers[league_exploiter_id] = init_replay_buffer(config.replay_buffer)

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
            evaluator=evaluator,
        )
    finally:
        # Cleanup
        main_worker.close()
        for worker in exploiter_workers:
            worker.close()
        evaluator.close()


if __name__ == "__main__":
    with wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING):
        main()
