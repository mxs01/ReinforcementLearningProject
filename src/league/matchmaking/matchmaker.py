"""
@fileoverview: This module implements a classic matchmaker that samples opponents based on ELO scores and a payoff matrix.
@module: league.matchmaking.matchmaker
@description: The ClassicMatchmaker class extends the AbstractMatchmaker to provide a specific implementation for sampling opponents in a league-based training setting.
"""

from typing import Optional
from src.league.matchmaking.base import AbstractMatchmaker
import random
from league.orchestrator.role_wrapper import AgentRole


class ClassicMatchmaker(AbstractMatchmaker):
    def sample_opponent(self, role: Optional[AgentRole] = None) -> tuple[int, int]:
        if role is not None and role == AgentRole.MAIN_EXPLOITER:
            return self.main_agent_id, self.main_agent_id

        sampled = random.random()
        if self.epsilon_pfsp < sampled:
            try:
                return self.scorer.get_most_similar_elo_id(self.main_agent_id)
            except RuntimeError:
                pass
        agent_id, opponent_id = self.payoff_matrix.sample_match()
        if opponent_id is None:
            return agent_id, agent_id
        return agent_id, opponent_id
