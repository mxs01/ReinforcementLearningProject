from typing import final, Optional, Literal, TypedDict
from hockey.hockey_env import HockeyEnv
import numpy as np
import torch
from dataclasses import dataclass
from league.orchestrator.base import Orchestrator
from league.orchestrator.role_wrapper import RoleWrapper, MainExploiterRole
import os
import logging
# Default action repeats to match standard training behavior
DEFAULT_ACTION_REPEATS = 2


class EpisodeResult(TypedDict):
    winner: Optional[int]
    score_main: float
    score_opponent: float
    steps: int
    transitions: list["TransitionState"]
    snapshot_taken: bool
    main_id: int
    opponent_id: int


@dataclass(frozen=True)
class TransitionState:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    done: bool

    # PPO extras (optional to keep replay-buffer training untouched)
    log_prob: Optional[float] = None
    value: Optional[float] = None
    terminated: Optional[bool] = None
    truncated: Optional[bool] = None
    done_for_gae: Optional[bool] = None
    pink_noise: np.ndarray | None = None

class LeagueWorker:
    def __init__(
        self,
        env: HockeyEnv,
        orchestrator: Orchestrator,
        role: Optional[RoleWrapper] = None,
        action_repeats: int = DEFAULT_ACTION_REPEATS,
    ) -> None:
        self._env = env
        self._orchestrator = orchestrator
        self._transition: list[TransitionState] = []
        self._role = role
        self._action_repeats = action_repeats

    def _determine_outcome(self, winner: Optional[int]) -> Literal["win", "draw", "loss"]:
        """Determine game outcome based on the environment's winner flag.

        Args:
            winner: Integer from info["winner"]. 1 = player 1 wins,
                    -1 = player 2 wins, 0 = draw, None = draw (fallback).
        """
        if winner == 1:
            return "win"
        elif winner == -1:
            return "loss"
        return "draw"

    def _reset_transitions(self) -> None:
        """Reset the transition list for a new episode."""
        self._transition = []

    @final
    def run_episode(self, agent_id: int) -> EpisodeResult:
        # Clear transitions from previous episode
        self._reset_transitions()

        # Reset returns (state, info) - state is from player 1 perspective
        state, _ = self._env.reset()
        done = False

        # Initialize score accumulators
        score_main = 0.0
        score_opponent = 0.0
        winner = None

        # Sample opponent based on role or matchmaker
        main_agent_id = agent_id
        role_enum = self._role.role if self._role else None
        opponent_agent_id = self.get_orchestrator().get_matchmaker().sample_opponent(role_enum, agent_id=main_agent_id)[1]
        # ===== SANITY: force fixed opponent (weak/strong or explicit id) =====
        force = os.environ.get("LEAGUE_FORCE_OPPONENT", "").strip().lower()
        force_id = os.environ.get("LEAGUE_FORCE_OPPONENT_ID", "").strip()

        if force_id != "":
            try:
                opponent_agent_id = int(force_id)
                logging.info(f"[FORCE_OPPONENT] forcing opponent_id={opponent_agent_id} (via LEAGUE_FORCE_OPPONENT_ID)")
            except ValueError:
                logging.warning(f"[FORCE_OPPONENT] invalid LEAGUE_FORCE_OPPONENT_ID={force_id!r} (ignored)")

        elif force in ("weak", "strong"):
            opponent_agent_id = 0 if force == "weak" else 1
            logging.info(f"[FORCE_OPPONENT] forcing opponent_id={opponent_agent_id} ({force})")
        # ================================================================

        main_agent = self._orchestrator.get_opponent_pool().get_opponent(main_agent_id)
        opponent_agent = self._orchestrator.get_opponent_pool().get_opponent(opponent_agent_id)

        # --- reset temporally correlated exploration at episode start ---
        if hasattr(main_agent, "reset_exploration"):
            main_agent.reset_exploration()

        # Main agent stays in TRAIN mode for exploration during data collection!
        # Only opponent is set to eval mode (deterministic behavior)
        main_agent._set_model_to_train()
        opponent_agent._set_model_to_eval()

        # for PPO test-runs, will delete later
        repeat_discount = os.environ.get("LEAGUE_REPEAT_DISCOUNT", "0") == "1"
        sync_opp_reward = os.environ.get("LEAGUE_SYNC_OPP_REWARD", "0") == "1"

        steps = 0
        while not done:
            # Main agent (Player 1) sees the standard observation
            obs_main = state

            # Get main agent's action (frozen across action_repeats)
            # Note: select_action returns (action, log_prob) tuple in train mode,
            # but only action array in eval mode
            action_main_result = main_agent.select_action(obs_main)
            if isinstance(action_main_result, tuple):
                lp = np.asarray(action_main_result[1])
                if lp.ndim > 0 and lp.size > 1:
                    logging.warning(f"[PPO] log_prob shape={lp.shape} (likely per-dim). You MUST sum over dims!")

            # Extract action array (handle both tuple and array returns)
            action_main = action_main_result[0] if isinstance(action_main_result, tuple) else action_main_result
            # ensure numpy action for env + storage
            if isinstance(action_main, torch.Tensor):
                action_main_np = action_main.detach().cpu().numpy().astype(np.float32)
            else:
                action_main_np = np.asarray(action_main, dtype=np.float32)

            action_main = action_main_np
            # PPO: store log_prob + value if available (on-policy training)
            log_prob_main = None
            value_main = None
            if isinstance(action_main_result, tuple) and len(action_main_result) >= 2:
                lp = action_main_result[1]
                # robust: torch scalar / numpy scalar / python float
                if isinstance(lp, torch.Tensor):
                    log_prob_main = float(lp.detach().cpu().item())
                else:
                    log_prob_main = float(np.asarray(lp).item())

                if hasattr(main_agent, "get_value"):
                    value_main = float(np.asarray(main_agent.get_value(obs_main)).reshape(-1)[0])

            # Step environment with both actions combined
            # Apply action_repeats to accumulate rewards (matching standard training)
            # The opponent re-observes and re-acts each sub-step, matching how
            # HockeyEnv_BasicOpponent internally re-computes opponent actions every step.
            total_reward_for_action = 0.0
            total_reward_opp_for_action = 0.0

            gamma = float(getattr(main_agent, "gamma", 0.99))

            terminated = False
            truncated = False
            next_state = state
            info = {}

            for k in range(self._action_repeats):
                # Opponent (Player 2) re-observes the MIRRORED observation each sub-step
                obs_opponent = self._env.obs_agent_two()
                action_opponent_result = opponent_agent.select_action(obs_opponent)
                action_opponent = action_opponent_result[0] if isinstance(action_opponent_result, tuple) else action_opponent_result
                if isinstance(action_opponent, torch.Tensor):
                    action_opponent = action_opponent.detach().cpu().numpy().astype(np.float32)
                else:
                    action_opponent = np.asarray(action_opponent, dtype=np.float32)
                combined_action = np.hstack([action_main, action_opponent]).astype(np.float32)
                if os.environ.get("LEAGUE_ACTION_STEP_SANITY", "0") == "1":
                    # only log very rarely to avoid overhead
                    if np.random.rand() < 0.001:
                        low = np.asarray(self._env.action_space.low, dtype=np.float32).reshape(-1)
                        high = np.asarray(self._env.action_space.high, dtype=np.float32).reshape(-1)
                        ca = combined_action
                        oob = np.logical_or(ca < low - 1e-6, ca > high + 1e-6)
                        logging.info(
                            f"[ACTION_SANITY] main_id={main_agent_id} opp_id={opponent_agent_id} "
                            f"ca_min={ca.min():.3f} ca_max={ca.max():.3f} "
                            f"oob_frac={oob.mean():.3f} oob_any={bool(oob.any())}"
                        )
                next_state, rewards, terminated, truncated, info = self._env.step(combined_action)

                r_main = float(np.asarray(rewards).reshape(-1)[0])

                if repeat_discount:
                    total_reward_for_action += (gamma ** k) * r_main
                else:
                    total_reward_for_action += r_main

                if sync_opp_reward:
                    # If rewards is a vector with both agents, use it. Otherwise use -main_reward as fallback.
                    try:
                        r_arr = np.asarray(rewards).reshape(-1)
                        if r_arr.size >= 2:
                            total_reward_opp_for_action += float(r_arr[1])
                        else:
                            total_reward_opp_for_action += -float(r_arr[0])
                    except Exception:
                        total_reward_opp_for_action += -r_main
                else:
                    total_reward_opp_for_action += self._env.get_reward_agent_two(self._env.get_info_agent_two())

                done = terminated or truncated
                if done:
                    break

            # Accumulate scores (use accumulated rewards from action_repeats)
            score_main += total_reward_for_action
            score_opponent += total_reward_opp_for_action

            # Store transition with ACCUMULATED reward (critical for matching standard training!)
            # IMPORTANT for compatibility:
            # - done (for off-policy) stays "terminated or truncated" (legacy behavior)
            # - done_for_gae is terminated-only (PPO/GAE)
            done_for_gae = bool(terminated) 
            pink_noise = getattr(main_agent, "last_pink_noise", None)
            if pink_noise is not None:
                pink_noise = np.asarray(pink_noise, dtype=np.float32).copy()

            transition = TransitionState(
                state=obs_main,
                action=action_main,
                reward=total_reward_for_action,
                next_state=next_state,
                done=done,
                log_prob=log_prob_main,
                value=value_main,
                terminated=bool(terminated),
                truncated=bool(truncated),
                done_for_gae=done_for_gae,
                pink_noise=pink_noise,
            )
            self._transition.append(transition)

            state = next_state
            steps += 1
            if done:
                winner = info.get("winner", None)

        # Update role statistics
        if self._role is not None:
            outcome = self._determine_outcome(winner)
            self._role.update_stats(outcome)

        self.get_orchestrator()._process_game_result(main_agent_id=main_agent_id, opponent_agent_id=opponent_agent_id, winner=winner)

        # Check if snapshot should be taken based on role
        snapshot_taken = False
        if self._role is not None and self._role.should_snapshot():
            self._orchestrator.snapshot(main_agent_id)
            snapshot_taken = True

        return {
            "winner": winner,
            "score_main": score_main,
            "score_opponent": score_opponent,
            "steps": steps,
            "transitions": self._transition,
            "snapshot_taken": snapshot_taken,
            "main_id": main_agent_id,
            "opponent_id": opponent_agent_id,
        }

    @final
    def get_orchestrator(self) -> Orchestrator:
        return self._orchestrator

    @final
    def get_env(self) -> HockeyEnv:
        return self._env

    @final
    def get_transitions(self) -> list[TransitionState]:
        return self._transition

    @final
    def get_role(self) -> Optional[RoleWrapper]:
        return self._role

    @final
    def set_role(self, role: RoleWrapper) -> None:
        self._role = role

    def check_exploiter_reset(self) -> bool:
        """Check if MainExploiter should reset to main agent weights."""
        if self._role is None:
            return False
        if not isinstance(self._role, MainExploiterRole):
            return False
        return self._role.should_reset_to_main()

    def reset_exploiter_stats(self) -> None:
        """Reset exploiter stats after weight copy."""
        if isinstance(self._role, MainExploiterRole):
            self._role.reset_stats()

    def close(self) -> None:
        """Clean up environment."""
        if self._env is not None:
            self._env.close()
