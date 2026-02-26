"""
@fileoverview: Role wrapper for league-based training with different agent roles.
@description: Defines different roles (MainAgent, MainExploiter, LeagueExploiter)
              for population-based training similar to AlphaStar.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum, auto
from typing import Literal, TYPE_CHECKING, Optional
import random

# prevents circular imports for type hints
if TYPE_CHECKING:
    from league.matchmaking.payoff_matrix import PayOffMatrix


class AgentRole(Enum):
    """Enum defining the different agent roles in the league."""

    MAIN_AGENT = auto()
    MAIN_EXPLOITER = auto()
    LEAGUE_EXPLOITER = auto()


class RoleWrapper(ABC):
    def __init__(self, agent_id: int, role: AgentRole) -> None:
        """Abstract wrapper for each role

        Args:
            agent_id (int): id for an agent
            role (AgentRole): role selected for the agent
        """
        self.agent_id = agent_id
        self.role = role
        self.games_played = 0
        self.wins = 0
        self.draws = 0
        self.losses = 0

    @abstractmethod
    def should_snapshot(self) -> bool:
        """Method to trigger a snapshot

        Returns:
            bool: flag which triggers snapshot
        """
        pass

    def update_stats(self, outcome: Literal["win", "draw", "loss"]) -> None:
        """Update the agent's statistics based on the outcome of a game.

        Args:
                outcome (Literal["win", "draw", "loss"]): Outcome of the game
        """
        self.games_played += 1
        if outcome == "win":
            self.wins += 1
        elif outcome == "draw":
            self.draws += 1
        else:
            self.losses += 1

    @abstractmethod
    def sample_opponent_ids(self, available_opponent_ids: list[int], main_agent_id: int, payoff_matrix: Optional[PayOffMatrix] = None) -> int:
        """Sample an opponent based on the role's specific strategy.

        Args:
            available_opponent_ids: List of all available opponent IDs in the pool
            main_agent_id: ID of the current main agent
            payoff_matrix: Optional PayoffMatrix for PFSP sampling

        Returns:
            The selected opponent ID
        """
        pass

    @property
    def win_rate(self) -> float:
        """Get the win rate

        Returns:
                float: The win rate calculated as (wins + 0.5 * draws) / games played
        """
        if self.games_played == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games_played


class MainAgentRole(RoleWrapper):
    """
    Main Agent: The primary agent being trained.
    - Plays against historical versions of itself (self-play)
    - Creates snapshots periodically to populate the league
    """

    def __init__(
        self,
        agent_id: int,
        snapshot_interval: int = 5000,
    ) -> None:
        super().__init__(agent_id, AgentRole.MAIN_AGENT)
        self.snapshot_interval = snapshot_interval
        self._games_since_snapshot = 0

    def update_stats(self, outcome: Literal["win", "draw", "loss"]) -> None:
        """Update stats and increment the snapshot counter after every episode."""
        super().update_stats(outcome)
        self._games_since_snapshot += 1

    def should_snapshot(self) -> bool:
        """Main agent takes snapshots periodically

        Returns:
            bool: flag which triggers snapshot
        """
        if self._games_since_snapshot >= self.snapshot_interval:
            self._games_since_snapshot = 0
            return True
        return False

    def sample_opponent_ids(self, available_opponent_ids: list[int], main_agent_id: int, payoff_matrix: "PayOffMatrix | None" = None) -> int:
        """Sample opponent using PFSP strategy from the league pool.

        Args:
            available_opponent_ids: List of all available opponent IDs in the pool
                                   (includes historical snapshots, weak/strong opponents)
            main_agent_id: ID of the current main agent
            payoff_matrix: PayoffMatrix for PFSP sampling
        Returns:
            The selected opponent ID
        """
        if payoff_matrix is None:
            # Fallback: uniform random
            if not available_opponent_ids:
                raise RuntimeError("No available opponents in the pool.")
            return random.choice(available_opponent_ids)

        # Use PayoffMatrix PFSP implementation
        _, opponent_id = payoff_matrix.sample_match()
        return opponent_id


class MainExploiterRole(RoleWrapper):
    """
    Main Exploiter: Focused on finding weaknesses in the current main agent.
    - Always plays against the most recent main agent
    - Does NOT add snapshots to the league (keeps exploits private)
    """

    def __init__(
        self,
        agent_id: int,
        reset_win_rate_threshold: float = 0.7,
        min_games_before_reset: int = 100,
    ) -> None:
        super().__init__(agent_id, AgentRole.MAIN_EXPLOITER)
        self.reset_win_rate_threshold = reset_win_rate_threshold
        self.min_games_before_reset = min_games_before_reset

    def should_snapshot(self) -> bool:
        """Exploiter should not make snapshots => always returns false

        Returns:
            bool: always false
        """
        return False

    def sample_opponent_ids(self, available_opponent_ids: list[int], main_agent_id: int, payoff_matrix: "PayOffMatrix | None" = None) -> int:
        """Always play against the main agent.

        Args:
            available_opponent_ids: List of available opponent IDs (ignored)
            main_agent_id: ID of the current main agent
            payoff_matrix: PayoffMatrix (ignored)
        Returns:
            The main agent ID
        """
        return main_agent_id

    def should_reset_to_main(self) -> bool:
        """Resetting function to restart the main exploiter to prevent from too narrow weakness search

        Returns:
                bool: True if the main exploiter should reset
        """
        if self.games_played < self.min_games_before_reset:
            return False
        return self.win_rate >= self.reset_win_rate_threshold

    def reset_stats(self) -> None:
        """Reset the exploiter statistics"""
        self.games_played = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0


class LeagueExploiterRole(RoleWrapper):
    """
    League Exploiter: Targets the entire historical league population.
    - Plays against all agents in the league
    - Creates snapshots when achieving high overall win rate
    """

    def __init__(
        self,
        agent_id: int,
        snapshot_win_rate_threshold: float = 0.7,
        min_games_before_snapshot: int = 200,
    ) -> None:
        super().__init__(agent_id, AgentRole.LEAGUE_EXPLOITER)
        self.snapshot_win_rate_threshold = snapshot_win_rate_threshold
        self.min_games_before_snapshot = min_games_before_snapshot
        self._has_snapshotted = False

    def sample_opponent_ids(self, available_opponent_ids: list[int], main_agent_id: int, payoff_matrix: "PayOffMatrix | None" = None) -> int:
        """Sample opponent from entire league pool using PFSP.

        Args:
            available_opponent_ids: List of all available opponent IDs
            main_agent_id: ID of the current main agent
            payoff_matrix: PayoffMatrix for PFSP sampling
        Returns:
            The selected opponent ID
        """
        # Fallback: uniform random
        if payoff_matrix is None:
            if not available_opponent_ids:
                raise RuntimeError("No available opponents in the pool.")
            return random.choice(available_opponent_ids)

        # pfsp sample from the entire league (including main agent and all snapshots)
        _, opponent_id = payoff_matrix.sample_match()
        return opponent_id

    def should_snapshot(self) -> bool:
        """Check if snapshot should be taken

        Returns:
                bool: Flag which indicates if we should take a snapshot
        """
        if self._has_snapshotted:
            return False
        if self.games_played < self.min_games_before_snapshot:
            return False
        if self.win_rate >= self.snapshot_win_rate_threshold:
            self._has_snapshotted = True
            return True
        return False
