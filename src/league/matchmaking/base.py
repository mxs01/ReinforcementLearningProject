"""
@fileoverview: This module defines AbstractMatchmaker, an abstract base class for matchmakers used in league-based training.
@module: league.matchmaking.base
@description: This module provides core matchmaking abstractions for selecting opponents based on Elo scores and payoff matrices in a league setting.
"""

from typing import Optional, final
from abc import abstractmethod, ABC

from league.orchestrator.role_wrapper import AgentRole
from league.matchmaking.elo_scorer import EloScorer
from league.matchmaking.payoff_matrix import PayOffMatrix


class AbstractMatchmaker(ABC):
    def __init__(self, main_agent_id: int, scorer: EloScorer, payoff_matrix: PayOffMatrix, epsilon_pfsp: float = 0.8):
        """Abstract Interface for a matchmaker used for league based training

        Args:
            main_agent_id (int): ID for the main agent used in the opponent pool
            scorer (EloScorer): elo based scorer
            payoff_matrix (PayOffMatrix): payoff matrix for sampling
            epsilon_pfsp (float, optional): eps for pfsp sampling. Defaults to 0.8.
        """
        self.scorer = scorer
        self.payoff_matrix = payoff_matrix
        self.epsilon_pfsp = epsilon_pfsp
        self.main_agent_id = main_agent_id

    @final
    def get_elo_scorer(self) -> EloScorer:
        """Getter for the elo scorer instance used by this matchmaker.

        Returns:
            EloScorer: elo scorer instance
        """
        return self.scorer

    @final
    def get_payoff_matrix(self) -> PayOffMatrix:
        """Getter for the payoff matrix instance used by this matchmaker.

        Returns:
            PayOffMatrix: payoff matrix instance
        """
        return self.payoff_matrix

    @final
    def get_main_agent_id(self) -> int:
        """Getter for the main agent id in the current matchmaker.

        Returns:
            int: main agent id 
        """
        return self.main_agent_id

    @final
    def set_main_agent_id(self, agent_id: int) -> None:
        """Getter for the main agent id in the current matchmaker. Needs to be run once before training to set the main agent id in both the payoff matrix and the elo scorer.

        Args:
            agent_id (int): The ID of the main agent to set.
        """
        self.main_agent_id = agent_id
        self.get_payoff_matrix().set_main_agent(agent_id)

    @final
    def update_matchmaking(self, agent_id: int, opponent_id: int, matrix_result: float, elo_result: float) -> None:
        """Updates both the payoff matrix and the Elo scorer with the results of a match.

        Args:
                agent_id (int): The ID of the agent that played (may differ from main_agent_id for exploiters).
                opponent_id (int): The ID of the opponent agent.
                matrix_result (float): The result to update in the payoff matrix (1, 0, or -1).
                elo_result (float): The result to update in the Elo scorer (1.0, 0.5, or 0.0).
        """
        self.get_payoff_matrix().update_payoff(main_agent_id=agent_id,
                                               opponent_id=opponent_id, result=matrix_result)

        self.get_elo_scorer().update_elo(agent_id=agent_id,
                                         opponent_id=opponent_id, result_score=elo_result)

    @abstractmethod
    def sample_opponent(self, role: Optional[AgentRole] = None, agent_id: Optional[int] = None) -> tuple[int, int]:
        """Samples the opponent from the opponent pool.

        Args:
                role: The role of the requesting agent (affects opponent selection strategy).
                agent_id: The ID of the requesting agent (used to return correct caller ID).

        Returns:
                tuple[int, int]: agent id, opponent id
        """
        pass
