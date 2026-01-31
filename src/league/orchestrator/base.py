"""
@fileoverview: This module defines the Abstract Interface for the orchestrator interface of the league system.
@module: league.orchestrator.base
@description: This module contains the abstract base class for the orchestrator used in league-based training.
"""

from abc import ABC, abstractmethod
from typing import Any, final

from src.league.opponent_pool import OpponentPoolBase
from src.league.matchmaking import PayOffMatrix


class OrchestratorBase(ABC):
    def __init__(self, opponent_pool: OpponentPoolBase, matchmaker: Any):
        self._opponent_pool = opponent_pool
        self._matchmaker = matchmaker

    @final
    def get_opponent_pool(self) -> OpponentPoolBase:
        return self._opponent_pool
