from typing import final, Optional, Literal
from hockey.hockey_env import HockeyEnv
import numpy as np
from dataclasses import dataclass
from src.league.orchestrator.base import OrchestratorBase
from src.league.role_wrapper import RoleWrapper, MainExploiterRole


@dataclass(frozen=True)
class TransitionState:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    done: bool


class LeagueWorker:
    def __init__(self, env: HockeyEnv, orchestrator: OrchestratorBase, role: Optional[RoleWrapper] = None) -> None:
        self._env = env
        self._orchestrator = orchestrator
        self._transition: list[TransitionState] = []
        self._role = role

    def _sample_opponent_id(self, main_agent_id: int) -> int:
        """Sample opponent based on role or matchmaker."""
        if self._role is not None:
            available_ids = self._orchestrator.get_opponent_pool().agents_ids.copy()
            return self._role.sample_opponent_ids(available_ids, main_agent_id)
        else:
            _, opponent_id = self._orchestrator.get_matchmaker().sample_opponent()
            return opponent_id

    def _determine_outcome(self, score_main: float, score_opp: float) -> Literal["win", "draw", "loss"]:
        """Determine game outcome based on scores."""
        if score_main > score_opp:
            return "win"
        elif score_main < score_opp:
            return "loss"
        return "draw"

    def _reset_transitions(self) -> None:
        """Reset the transition list for a new episode."""
        self._transition = []

    @final
    def run_episode(self, agent_id: int) -> list[TransitionState]:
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
        opponent_agent_id = self._sample_opponent_id(main_agent_id)

        main_agent = self._orchestrator.get_opponent_pool().get_opponent(main_agent_id)
        opponent_agent = self._orchestrator.get_opponent_pool().get_opponent(opponent_agent_id)

        main_agent._set_model_to_eval()
        opponent_agent._set_model_to_eval()

        steps = 0
        while not done:
            # Main agent (Player 1) sees the standard observation
            obs_main = state

            # Opponent (Player 2) needs the MIRRORED observation!
            # This is crucial - Player 2 sees the world from the other side
            obs_opponent = self._env.obs_agent_two()

            # Get actions from both agents
            action_main = main_agent.select_action(obs_main)
            action_opponent = opponent_agent.select_action(obs_opponent)

            # Step environment with both actions combined
            combined_action = np.hstack([action_main, action_opponent])
            next_state, rewards, terminated, truncated, info = self._env.step(
                combined_action)

            rewards_opp = self.get_env().get_reward_agent_two(
                self.get_env().get_info_agent_two())

            # Accumulate scores
            score_main += rewards
            score_opponent += rewards_opp

            transition = TransitionState(
                state=obs_main, action=action_main, reward=rewards, next_state=next_state, done=done)
            self._transition.append(transition)

            state = next_state
            steps += 1
            done = terminated or truncated
            if done:
                winner = info.get("winner", None)

        # Update role statistics
        if self._role is not None:
            outcome = self._determine_outcome(score_main, score_opponent)
            self._role.update_stats(outcome)

        self.get_orchestrator()._process_game_result(main_agent_id=main_agent_id,
                                                     opponent_agent_id=opponent_agent_id, score_agent_a=score_main, score_agent_b=score_opponent)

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
    def get_orchestrator(self) -> OrchestratorBase:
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


class MainExploiterWorker(LeagueWorker):
    def __init__(self, env: HockeyEnv, orchestrator: OrchestratorBase, role: MainExploiterRole) -> None:
        super().__init__(env, orchestrator, role)

    def _sample_opponent_id(self, main_agent_id: int) -> int:
        """Sample opponent for the Main Exploiter - always the main agent.

        Args:
                main_agent_id (int): ID of the main agent

        Returns:
                int: main agent ID
        """
        return main_agent_id
