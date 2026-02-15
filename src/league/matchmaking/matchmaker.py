"""
@fileoverview: This module implements a classic matchmaker that samples opponents based on ELO scores and a payoff matrix.
@module: league.matchmaking.matchmaker
@description: The ClassicMatchmaker class extends the AbstractMatchmaker to provide a specific implementation for sampling opponents in a league-based training setting.
"""

from typing import Optional
from league.matchmaking.base import AbstractMatchmaker
from league.matchmaking.elo_scorer import EloScorer
from league.matchmaking.payoff_matrix import PayOffMatrix
import random
from league.orchestrator.role_wrapper import AgentRole


class ClassicMatchmaker(AbstractMatchmaker):
    def __init__(
        self,
        main_agent_id: int,
        scorer: EloScorer,
        payoff_matrix: PayOffMatrix,
        epsilon_pfsp: float = 0.8,
        opponent_sticky_prob: float = 0.3,
    ):
        """Classic matchmaker with opponent stickiness to smooth transitions.

        Args:
            main_agent_id: ID of the main agent.
            scorer: ELO scorer instance.
            payoff_matrix: Payoff matrix instance.
            epsilon_pfsp: Probability of using PFSP vs ELO matching.
            opponent_sticky_prob: Probability of re-using the previous opponent
                to reduce non-stationarity shocks from abrupt opponent switches.
                Set to 0.0 to disable stickiness.
        """
        super().__init__(main_agent_id=main_agent_id, scorer=scorer, payoff_matrix=payoff_matrix, epsilon_pfsp=epsilon_pfsp)
        self.opponent_sticky_prob = opponent_sticky_prob
        # Per-caller stickiness to prevent cross-role contamination.
        # Previously a single _last_opponent_id was shared: when main_exploiter
        # set it to main_agent_id, the next main_agent call could replay against
        # the live training agent instead of a snapshot.
        self._last_opponent_by_caller: dict[int, int] = {}

    def sample_opponent(self, role: Optional[AgentRole] = None, agent_id: Optional[int] = None) -> tuple[int, int]:
        caller_id = agent_id if agent_id is not None else self.main_agent_id

        if role is not None and role == AgentRole.MAIN_EXPLOITER:
            return caller_id, self.main_agent_id

        # Opponent stickiness: with some probability, keep the same opponent
        # to reduce non-stationarity shocks from abrupt opponent switches
        last_opp = self._last_opponent_by_caller.get(caller_id)
        if (
            last_opp is not None
            and self.opponent_sticky_prob > 0.0
            and random.random() < self.opponent_sticky_prob
        ):
            return caller_id, last_opp

        sampled = random.random()
        if self.epsilon_pfsp < sampled:
            try:
                result = self.scorer.get_most_similar_elo_id(self.main_agent_id)
                self._last_opponent_by_caller[caller_id] = result[1]
                return result
            except RuntimeError:
                pass
        agent_id_sampled, opponent_id = self.payoff_matrix.sample_match()
        if opponent_id is None:
            self._last_opponent_by_caller[caller_id] = agent_id_sampled
            return agent_id_sampled, agent_id_sampled
        self._last_opponent_by_caller[caller_id] = opponent_id
        return agent_id_sampled, opponent_id
