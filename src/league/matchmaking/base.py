"""
@fileoverview: This class is an abstract base class for the opponent pool used in league-based training.
@module: league.opponent_pool.opponent_pool
@description: This module implements an opponent pool to manage different opponent policies in a league setting
"""

from typing import Optional, final
from abc import abstractmethod, ABC

from league.orchestrator.role_wrapper import AgentRole
from league.matchmaking.elo_scorer import EloScorer
from league.matchmaking.payoff_matrix import PayOffMatrix


class AbstractMatchmaker(ABC):
    def __init__(self, main_agent_id: int, scorer: EloScorer, payoff_matrix: PayOffMatrix, epsilon_pfsp: float = 0.8):
        self.scorer = scorer
        self.payoff_matrix = payoff_matrix
        self.epsilon_pfsp = epsilon_pfsp
        self.main_agent_id = main_agent_id
        # Ensure the main agent is registered in the payoff matrix so sampling works immediately
        self.get_payoff_matrix().assign_agent_id(main_agent_id)
        self.get_elo_scorer().add_agent(main_agent_id)

    @final
    def get_elo_scorer(self) -> EloScorer:
        return self.scorer

    @final
    def get_payoff_matrix(self) -> PayOffMatrix:
        return self.payoff_matrix

    @final
    def get_main_agent_id(self) -> int:
        return self.main_agent_id

    @final
    def set_main_agent_id(self, agent_id: int) -> None:
        self.main_agent_id = agent_id

    @final
    def update_matchmaking(self, opponent_id: int, matrix_result: float, elo_result: float) -> None:
        """Updates both the payoff matrix and the Elo scorer with the results of a match.

        Args:
                opponent_id (int): The ID of the opponent agent.
                matrix_result (float): The result to update in the payoff matrix (1, 0, or -1).
                elo_result (float): The result to update in the Elo scorer (1.0, 0.5, or 0.0).
        """
        self.get_payoff_matrix().update_payoff(main_agent_id=self.main_agent_id,
                                               opponent_id=opponent_id, result=matrix_result)

        self.get_elo_scorer().update_elo(agent_id=self.main_agent_id,
                                         opponent_id=opponent_id, result_score=elo_result)

    @abstractmethod
    def sample_opponent(self, role: Optional[AgentRole] = None) -> tuple[int, int]:
        """Samples the opponent from the opponent pool.
        Returns:
                tuple[int, int]: agent id, opponent id
        """
        pass
