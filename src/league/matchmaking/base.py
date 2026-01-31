"""
@fileoverview: This class is an abstract base class for the opponent pool used in league-based training.
@module: league.opponent_pool.opponent_pool
@description: This module implements an opponent pool to manage different opponent policies in a league setting
"""

from typing import Optional
from abc import abstractmethod, ABC
from src.league.matchmaking.elo_scorer import EloScorer
from src.league.matchmaking.payoff_matrix import PayOffMatrix


class AbstractMatchmaker(ABC):
    def __init__(self, main_agent_id: int, scorer: EloScorer, payoff_matrix: PayOffMatrix, epsilon_pfsp: float = 0.8):
        self.scorer = scorer
        self.payoff_matrix = payoff_matrix
        self.epsilon_pfsp = epsilon_pfsp
        self.main_agent_id = main_agent_id

    @abstractmethod
    def sample_opponent(self) -> tuple[int, int]:
        """Samples the opponent from the opponent pool.
        Returns:
                tuple[int, int]: _description_
        """
        pass
