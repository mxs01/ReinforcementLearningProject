"""
@fileoverview: Abstract base class for opponent pools in a league setting.
@module: league.opponent_pool.base
@description: This module defines the abstract base class for opponent pools used in league-based training
"""

from abc import ABC, abstractmethod
from typing import Any, final
from src.agents.base import AbstractAgent


class OpponentPoolBase(ABC):
    def __init__(self, max_pool_size: int) -> None:
        self.max_pool_size = max_pool_size

        self.agents = {}
        self.agents_ids: list[int] = []

        self.available_ids = set()

        self.milestones = set()

        self.idx = 0

    @final
    def get_opponent(self, agent_id: int) -> AbstractAgent:
        if agent_id not in self.agents_ids:
            raise RuntimeError(
                f"Agent id {agent_id} not found in opponent pool.")
        return self.agents[agent_id]

    @final
    def _add_opponent(self, opponent: AbstractAgent, is_milestone: bool = False) -> tuple[int, bool]:
        """Add an opponent to the OpponentPool 

        Args:
            opponent (AbstractAgent): new agent 
            is_milestone (bool, optional): flag if it is a milestone opponent. Defaults to False.

        Returns:
            tuple[int, bool]: new assigned id, flag if we need to clean the payoff matrix + elo score.
        """
        clean_payoff_matrix_and_elo = False
        if len(self.agents) >= self.max_pool_size:
            new_agent_id = self._prune_opponents()
            clean_payoff_matrix_and_elo = True
        new_agent_id = self.available_ids.pop()
        self.agents[new_agent_id] = opponent
        self.agents_ids.append(new_agent_id)
        if is_milestone:
            self.milestones.add(new_agent_id)

        return new_agent_id, clean_payoff_matrix_and_elo

    @final
    def _prune_opponents(self) -> int:
        """Prune opponents from the pool to maintain the maximum pool size.
        Returns:
            int: The id of the removed agent.
        """
        non_milestone_candidates = [
            agent_id for agent_id in self.agents_ids if agent_id not in self.milestones]
        # If all agents are milestones, we delete the oldest one
        if not non_milestone_candidates:
            deleted_agent_id = self.agents_ids[0]
        else:
            deleted_agent_id = non_milestone_candidates[0]
        self.agents.pop(deleted_agent_id)
        self.agents_ids.remove(deleted_agent_id)
        self.available_ids.add(deleted_agent_id)
        return deleted_agent_id

    @abstractmethod
    def sample_opponent(self) -> AbstractAgent:
        """Sample an opponent from the opponent pool.

        Returns:
            AbstractAgent: The sampled opponent agent.
        """
        pass
