from src.league.matchmaking.base import AbstractMatchmaker
import random


class ClassicMatchmaker(AbstractMatchmaker):
    def sample_opponent(self) -> tuple[int, int]:
        sampled = random.random()
        if self.epsilon < sampled:
            return self.payoff_matrix.sample_match()
        return self.scorer.get_most_similar_elo_id(self.main_agent_id)
