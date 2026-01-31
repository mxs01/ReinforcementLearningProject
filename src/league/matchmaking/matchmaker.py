from src.league.matchmaking.base import AbstractMatchmaker


class ClassicMatchmaker(AbstractMatchmaker):
    def sample_opponent(self) -> tuple[int, int]:
        return self.payoff_matrix.sample_match()
    
    
    
    def __repr__(self) -> str:
        return "ClassicMatchmaker()"
