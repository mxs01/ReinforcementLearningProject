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

        self.milestones = set()

        self.idx = 0

    @final
    def _add_opponent(self, opponent: AbstractAgent, is_milestone: bool = False) -> None:
        clean_payoff_matrix = False
        if len(self.agents) >= self.max_pool_size:
            self._prune_opponents()
            clean_payoff_matrix = True
        self.agents[self.idx] = opponent
        self.agents_ids.append(self.idx)
        if is_milestone:
            self.milestones.add(self.idx)

        return clean_payoff_matrix

    @final
    def _prune_opponents(self) -> None:
        """Prune opponents from the pool to maintain the maximum pool size.
        """
        non_milestone_candidates = [
            agent_id for agent_id in self.agents_ids if agent_id not in self.milestones
        ]
        # If all agents are milestones, we delete the oldest one
        if not non_milestone_candidates:
            deleted_agent_id = self.agents_ids[0]
        else:
            deleted_agent_id = non_milestone_candidates[0]
        self.agents.pop(deleted_agent_id)
        self.agents_ids.remove(deleted_agent_id)

    @abstractmethod
    def sample_opponent(self) -> AbstractAgent:
        """Sample an opponent from the opponent pool.

        Returns:
            AbstractAgent: The sampled opponent agent.
        """
        pass
