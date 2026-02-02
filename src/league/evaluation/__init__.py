"""
@fileoverview: Evaluation module for league-based training.
@module: league.evaluation
"""

from .base import Evaluator, EvaluationResult
from .league_evaluator import (
    LeagueEvaluator
)

__all__ = [
    "Evaluator",
    "EvaluationResult",
    "BaselineEvaluator",
    "LeagueEvaluator",
]
