"""
@fileoverview: Abstract base class for opponent pools in a league setting.
@module: league.opponent_pool.base
@description: This module defines the abstract base class for opponent pools used in league-based training
"""

from typing import final
from agents.base import AbstractAgent


class OpponentPool:
    def __init__(self, max_pool_size: int) -> None:
        self.max_pool_size = max_pool_size

        self.agents: dict[int, AbstractAgent] = {}
        self._agents_ids: list[int] = []

        self.available_ids = set(range(max_pool_size))

        self.milestones: set[int] = set()
        # Agents that should never be removed
        self.never_delete: set[int] = set()

    @final
    def get_opponent(self, agent_id: int) -> AbstractAgent:
        if agent_id not in self._agents_ids:
            raise RuntimeError(
                f"Agent id {agent_id} not found in opponent pool.")
        return self.agents[agent_id]

    @final
    def get_agent_ids(self) -> list[int]:
        """Return a copy of current agent ids to prevent external mutation."""
        return list(self._agents_ids)

    @final
    def add_agent(
        self,
        opponent: AbstractAgent,
        is_milestone: bool = False,
        never_delete: bool = False,
    ) -> tuple[int, bool]:
        """Add an opponent to the OpponentPool

        Args:
            opponent (AbstractAgent): new agent
            is_milestone (bool, optional): flag if it is a milestone opponent. Defaults to False.
            never_delete (bool, optional): flag if agent should never be removed. Defaults to False.

        Returns:
            tuple[int, bool]: new assigned id, flag if we need to clean the payoff matrix + elo score.
        """
        clean_payoff_matrix_and_elo = False
        if len(self.agents) >= self.max_pool_size:
            self._prune_opponents()
            clean_payoff_matrix_and_elo = True

        new_agent_id = min(self.available_ids)
        self.available_ids.remove(new_agent_id)
        self.agents[new_agent_id] = opponent
        self._agents_ids.append(new_agent_id)
        if is_milestone:
            self.milestones.add(new_agent_id)
        if never_delete:
            self.never_delete.add(new_agent_id)

        return new_agent_id, clean_payoff_matrix_and_elo

    @final
    def _prune_opponents(self) -> int:
        """Prune opponents from the pool to maintain the maximum pool size.

        Priority for removal (lowest to highest protection):
        1. Non-milestone, non-never_delete agents (first to be removed)
        2. Milestone agents (protected, but can be removed if no other option)
        3. never_delete agents (never removed)

        Returns:
            int: The id of the removed agent.

        Raises:
            RuntimeError: If all agents are marked as never_delete.
        """
        # First try: remove non-milestone, non-never_delete agents
        candidates = [
            agent_id for agent_id in self._agents_ids if agent_id not in self.milestones and agent_id not in self.never_delete]

        if candidates:
            deleted_agent_id = candidates[0]
        else:
            # Second try: remove milestone agents (but not never_delete)
            milestone_candidates = [
                agent_id for agent_id in self._agents_ids if agent_id in self.milestones and agent_id not in self.never_delete]
            if milestone_candidates:
                deleted_agent_id = milestone_candidates[0]
                self.milestones.remove(deleted_agent_id)
            else:
                # All remaining agents are never_delete - cannot prune
                raise RuntimeError(
                    "Cannot prune opponent pool: all agents are marked as never_delete. " "Increase max_pool_size or reduce never_delete agents.")

        self.agents.pop(deleted_agent_id)
        self._agents_ids.remove(deleted_agent_id)
        self.available_ids.add(deleted_agent_id)
        return deleted_agent_id
