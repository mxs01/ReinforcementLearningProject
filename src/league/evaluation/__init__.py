"""
@fileoverview: Evaluation module for league-based training.
@module: league.evaluation
"""

from src.league.evaluation.base import Evaluator, EvaluationResult
from league.evaluation.league_evaluator import (
    BaselineEvaluator,
    LeagueEvaluator,
)

__all__ = [
    "Evaluator",
    "EvaluationResult",
    "BaselineEvaluator",
    "LeagueEvaluator",
]
