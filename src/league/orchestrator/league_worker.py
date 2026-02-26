"""
@fileoverview: Worker module used for running games by the orchestrator in league-based training.
"""

from typing import final, Optional, Literal, TypedDict
from hockey.hockey_env import HockeyEnv
import numpy as np
import torch
from dataclasses import dataclass
from league.orchestrator.base import Orchestrator
from league.orchestrator.role_wrapper import RoleWrapper, MainExploiterRole

import logging


class EpisodeResult(TypedDict):
    """Results Interface for a single episode run by the LeagueWorker."""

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

    # PPO extras (optional, None if not provided by agent)
    log_prob: Optional[float] = None
    value: Optional[float] = None
    terminated: Optional[bool] = None
    truncated: Optional[bool] = None
    done_for_gae: Optional[bool] = None
    noise: np.ndarray | None = None
    z: np.ndarray | None = None 


class LeagueWorker:
    def __init__(
        self,
        env: HockeyEnv,
        orchestrator: Orchestrator,
        role: Optional[RoleWrapper] = None,
        action_repeats: int = 2,
    ) -> None:
        """Worker object to handle individual game. Started by the orchestrator and sends results back to the orchestrator.

        Args:
            env (HockeyEnv): Hockey OpenAI gym env
            orchestrator (Orchestrator): Orchestrator instance, which started the worker.
            role (Optional[RoleWrapper], optional): The role of the worker (e.g. MainExploiterRole). Defaults to None.
            action_repeats (int, optional): Action repeats per step. Used to increase the signal for a single action in the environment. Defaults to 2.
        """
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
        """Utility method to reset the transitions collected."""
        self._transition = []

    @final
    def run_episode(self, agent_id: int) -> EpisodeResult:
        """Run an episode from the worker

        Args:
            agent_id (int): ID of the main agent controlled by this worker, used for matchmaking and result processing in the orchestrator.

        Returns:
            EpisodeResult: Results of the episode, including winner, scores, transitions, and snapshot info. (needs to be reported to the orchestrator)
        """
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
        opponent_agent_id = self.get_orchestrator().get_matchmaker().sample_opponent(
            role_enum, agent_id=main_agent_id
        )[1]
        main_agent = self._orchestrator.get_opponent_pool().get_opponent(main_agent_id)
        opponent_agent = self._orchestrator.get_opponent_pool().get_opponent(opponent_agent_id)

        # --- reset temporally correlated exploration at episode start ---
        if hasattr(main_agent, "reset_exploration"):
            main_agent.reset_exploration()

        # --- Disable exploration noise for MAIN_EXPLOITER only ---
        # We want exploiter to be a stable opponent; also avoids PPO logp mismatch if noise isn't stored.
        if role_enum == "main_exploiter":
            if hasattr(main_agent, "_noise"):
                main_agent._noise = None
            if hasattr(main_agent, "last_noise"):
                main_agent.last_noise = None

        main_agent._set_model_to_train()
        opponent_agent._set_model_to_eval()

        steps = 0
        while not done:
            obs_main = state

            action_main_result = main_agent.select_action(obs_main)

            # --- capture pre-tanh z (preferred) ---
            z_main = None
            if isinstance(action_main_result, tuple):
                # expected: (action, log_prob) or (action, log_prob, z)
                if len(action_main_result) >= 3:
                    z_main = action_main_result[2]
                else:
                    z_main = getattr(main_agent, "last_z", None)
            else:
                z_main = getattr(main_agent, "last_z", None)

            # PPO: store log_prob + value if available (on-policy training)
            log_prob_main = None
            value_main = None

            if isinstance(action_main_result, tuple) and len(action_main_result) >= 2:
                log_prob = action_main_result[1]
                if log_prob is None:
                    log_prob_main = None
                elif isinstance(log_prob, torch.Tensor):
                    log_prob = log_prob.detach().cpu()
                    log_prob_main = float(log_prob.sum().item()) if log_prob.numel() > 1 else float(log_prob.item())
                else:
                    log_prob = np.asarray(log_prob)
                    log_prob_main = float(log_prob.sum()) if log_prob.size > 1 else float(log_prob.item())

                if log_prob is not None:
                    lp_np = log_prob.numpy() if isinstance(log_prob, torch.Tensor) else np.asarray(log_prob)
                    if lp_np.ndim > 0 and lp_np.size > 1:
                        logging.warning(
                            f"[PPO] log_prob shape={lp_np.shape} (per-dim). Will SUM over dims for joint logp."
                        )

            # Extract action array (handle both tuple and array returns)
            action_main = action_main_result[0] if isinstance(action_main_result, tuple) else action_main_result

            # Convert action to numpy array for the environment
            if isinstance(action_main, torch.Tensor):
                action_main = action_main.detach().cpu().numpy().astype(np.float32)
            else:
                action_main = np.asarray(action_main, dtype=np.float32)

            # Convert z to numpy for storage (optional)
            z_main_np = None
            if z_main is not None:
                if isinstance(z_main, torch.Tensor):
                    z_main_np = z_main.detach().cpu().numpy().astype(np.float32)
                else:
                    z_main_np = np.asarray(z_main, dtype=np.float32)
                z_main_np = z_main_np.copy()

            if log_prob_main is not None and hasattr(main_agent, "get_value"):
                value_main = float(np.asarray(main_agent.get_value(obs_main)).reshape(-1)[0])

            total_reward_for_action = 0.0
            total_reward_opp_for_action = 0.0

            terminated = False
            truncated = False
            next_state = state
            info = {}

            # repeat a given action for action_repeats steps
            for _ in range(self._action_repeats):
                obs_opponent = self._env.obs_agent_two()
                action_opponent_result = opponent_agent.select_action(obs_opponent)
                action_opponent = action_opponent_result[0] if isinstance(action_opponent_result, tuple) else action_opponent_result

                if isinstance(action_opponent, torch.Tensor):
                    action_opponent = action_opponent.detach().cpu().numpy().astype(np.float32)
                else:
                    action_opponent = np.asarray(action_opponent, dtype=np.float32)

                combined_action = np.hstack([action_main, action_opponent]).astype(np.float32)

                next_state, rewards, terminated, truncated, info = self._env.step(combined_action)

                total_reward_for_action += float(np.asarray(rewards).reshape(-1)[0])
                total_reward_opp_for_action += float(self._env.get_reward_agent_two(self._env.get_info_agent_two()))

                done = terminated or truncated
                if done:
                    break

            score_main += total_reward_for_action
            score_opponent += total_reward_opp_for_action

            # PPO/GAE: terminated-only
            done_for_gae = bool(terminated)

            # Store per-step exploration noise if present (for PPO logp consistency / debugging)
            noise = getattr(main_agent, "last_noise", None)
            if noise is not None:
                noise = np.asarray(noise, dtype=np.float32).copy()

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
                noise=noise,
                z=z_main_np,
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
        """Getter for the orchestrator instance

        Returns:
            Orchestrator: orchestrator instance
        """
        return self._orchestrator

    @final
    def get_env(self) -> HockeyEnv:
        """Getter for the env instance

        Returns:
            HockeyEnv: hockey env used in the worker
        """
        return self._env

    @final
    def get_transitions(self) -> list[TransitionState]:
        """Getter for the transition states

        Returns:
            list[TransitionState]: transition states
        """
        return self._transition

    @final
    def get_role(self) -> Optional[RoleWrapper]:
        """Getter for the role of the worker (e.g. MainExploiterRole)"""
        return self._role

    @final
    def set_role(self, role: RoleWrapper) -> None:
        """Setter for the role attribute

        Args:
            role (RoleWrapper): selected role
        """
        self._role = role

    def check_exploiter_reset(self) -> bool:
        """check if main exploiter should reset its weights. This is important that main exploiter is
        does not converge to stuck in a really niche policy.

        Returns:
            bool: flag to indicate if exploiter should reset to main agent weights
        """
        if self._role is None:
            return False
        if not isinstance(self._role, MainExploiterRole):
            return False
        return self._role.should_reset_to_main()

    def reset_exploiter_stats(self) -> None:
        """Reset the stats of the exploiter. Needs to be called when the exploiter is resetted."""
        if isinstance(self._role, MainExploiterRole):
            self._role.reset_stats()

    def close(self) -> None:
        """Closes an env session, when worker instance is closed."""
        if self._env is not None:
            self._env.close()
