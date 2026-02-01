"""
@fileoverview: This module contains the opponent pool used in the league based training.
@module: league.opponent_pool
@description: The module implements an opponent pool to manage different opponent policies in a league setting. It contains sampling and storing of snapshots of opponent policies.
"""

from src.league.opponent_pool.base import OpponentPoolBase
from src.agents.base import AbstractAgent


class OpponentPool(OpponentPoolBase):
    """Concrete implementation of opponent pool for league training."""

    def __init__(self, max_pool_size: int) -> None:
        super().__init__(max_pool_size)
        self.next_id = 0
        self.available_ids = set(range(max_pool_size))

    def sample_opponent(self) -> AbstractAgent:
        """Random sampling - actual logic is in Matchmaker."""

        if not self.agents_ids:
            raise RuntimeError("No agents in pool")
        agent_id = random.choice(self.agents_ids)
        return self.get_opponent(agent_id)
