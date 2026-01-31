"""
	@fileoverview: This class is an abstract base class for the opponent pool used in league-based training.
	@module: league.opponent_pool.opponent_pool
	@description: This module implements an opponent pool to manage different opponent policies in a league setting
"""


from typing import Literal
from abc import abstractmethod, ABC
from src.league.matchmaking.elo_scorer import AbstractMatchScorer
from src.league.matchmaking.payoff_matrix import PayOffMatrix


class AbstractMatchmaker(ABC):

    def __init__(self, scorer: AbstractMatchScorer, payoff_matrix: PayOffMatrix):
        self.scorer = scorer
        self.payoff_matrix = payoff_matrix

    @abstractmethod
    def sample_opponent(self) -> Literal[int, int]:
        """Samples the opponent from the opponent pool.
                Returns:
                        Literal[int, int]: _description_
                """
        pass
    
    def find_most_challenging_opponent(self, agent_id: int) -> int:
        pass
    
    def find_most_similar_opponent(self, agent_id: int) -> int:
        pass

    def __repr__(self):
        return "AbstractMatchmaker()"
