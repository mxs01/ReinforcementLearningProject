"""
@fileoverview: Role wrapper for league-based training with different agent roles.
@module: league.role_wrapper
@description: Defines different roles (MainAgent, MainExploiter, LeagueExploiter)
              for population-based training similar to AlphaStar.
"""

from abc import ABC, abstractmethod
from enum import Enum, auto
from typing import List, Literal, Optional
import random


class AgentRole(Enum):
    """Enum defining the different agent roles in the league."""

    MAIN_AGENT = auto()  # The primary agent being trained
    MAIN_EXPLOITER = auto()  # Exploiter focused on finding weaknesses in main agent
    LEAGUE_EXPLOITER = auto()  # Exploiter that targets the entire league


class RoleWrapper(ABC):
    def __init__(self, agent_id: int, role: AgentRole) -> None:
        self.agent_id = agent_id
        self.role = role
        self.games_played = 0
        self.wins = 0
        self.draws = 0
        self.losses = 0

    @abstractmethod
    def sample_opponent_ids(self, available_opponent_ids: List[int], main_agent_id: int) -> int:
        """Sample an opponent based on the role's specific strategy.

        Args:
            available_opponent_ids: List of all available opponent IDs in the pool
            main_agent_id: ID of the current main agent

        Returns:
            The selected opponent ID
        """
        pass

    @abstractmethod
    def should_snapshot(self) -> bool:
        """Check if the agent should create a snapshot of itself to add to the league."""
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
    - Uses PFSP (Prioritized Fictitious Self-Play) for opponent selection
    - Creates snapshots periodically to populate the league
    """

    def __init__(
        self,
        agent_id: int,
        snapshot_interval: int = 1000,
        pfsp_probability: float = 0.5,
    ) -> None:
        super().__init__(agent_id, AgentRole.MAIN_AGENT)
        self.snapshot_interval = snapshot_interval
        self.pfsp_probability = pfsp_probability
        self._games_since_snapshot = 0

    def sample_opponent_ids(self, available_opponent_ids: List[int], main_agent_id: int) -> int:
        """Sample opponent using PFSP from historical versions.

        Args:
                available_opponent_ids (List[int]): List of available opponent IDs
                main_agent_id (int): ID of the current main agent

        Returns:
                int: Selected opponent ID
        """
        self._games_since_snapshot += 1

        if not available_opponent_ids:
            return main_agent_id  # Self-play fallback

        # With probability pfsp_probability, use PFSP, else uniform random
        if random.random() < self.pfsp_probability:
            # PFSP: Prefer opponents where we have ~50% win rate (most learning potential)
            # For now, random selection - could be enhanced with payoff-matrix integration
            return random.choice(available_opponent_ids)
        else:
            return random.choice(available_opponent_ids)

    def should_snapshot(self) -> bool:
        """Snapshot periodically based on games played."""
        if self._games_since_snapshot >= self.snapshot_interval:
            self._games_since_snapshot = 0
            return True
        return False


class MainExploiterRole(RoleWrapper):
    """
    Main Exploiter: Focused on finding weaknesses in the current main agent.
    - Always plays against the most recent main agent
    - Resets when it beats the main agent consistently (win rate > threshold)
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
        self._should_reset = False

    def sample_opponent_ids(self, available_opponent_ids: List[int], main_agent_id: int) -> int:
        """Always returns the main_agent ID because the main exploiter only plays against this agent.

        Args:
                available_opponent_ids (List[int]): List of available opponent IDs
                main_agent_id (int): ID of the current main agent

        Returns:
                int: main agent ID
        """
        return main_agent_id

    def should_snapshot(self) -> bool:
        return False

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


class LeagueExploiterRole(RoleWrapper):
    """
    League Exploiter: Targets the entire historical league population.
    - Plays against all agents in the league
    - Uses PFSP to find exploitable opponents
    - Creates snapshots when achieving high overall win rate
    """

    def __init__(
        self,
        agent_id: int,
        snapshot_win_rate_threshold: float = 0.7,
        min_games_before_snapshot: int = 200,
        pfsp_probability: float = 0.8,
    ) -> None:
        super().__init__(agent_id, AgentRole.LEAGUE_EXPLOITER)
        self.snapshot_win_rate_threshold = snapshot_win_rate_threshold
        self.min_games_before_snapshot = min_games_before_snapshot
        self.pfsp_probability = pfsp_probability
        self._has_snapshotted = False

    def sample_opponent_ids(self, available_opponent_ids: List[int], main_agent_id: int) -> int:
        """Sample opponent using PFSP from the league.

        Args:
                available_opponent_ids (List[int]): List of available opponent IDs
                main_agent_id (int): ID of the current main agent

        Returns:
                int: Selected opponent ID
        """
        if not available_opponent_ids:
            return main_agent_id

        # PFSP: Prioritize opponents we struggle against
        if random.random() < self.pfsp_probability:
            return random.choice(available_opponent_ids)
        else:
            return random.choice(available_opponent_ids)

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
