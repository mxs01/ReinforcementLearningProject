"""
@fileoverview: This module defines the Abstract Interface for the orchestrator interface of the league system.
@module: league.orchestrator.base
@description: This module contains the abstract base class for the orchestrator used in league-based training.
"""

from abc import ABC, abstractmethod
from typing import Any, Literal, final

import copy
import torch

from src.league.matchmaking import AbstractMatchmaker
from src.league.opponent_pool import OpponentPoolBase


class OrchestratorBase(ABC):
    def __init__(self, opponent_pool: OpponentPoolBase, matchmaker: AbstractMatchmaker) -> None:
        self._opponent_pool = opponent_pool
        self._matchmaker = matchmaker

    @final
    def get_matchmaker(self) -> AbstractMatchmaker:
        return self._matchmaker

    @final
    def get_opponent_pool(self) -> OpponentPoolBase:
        return self._opponent_pool

    @abstractmethod
    def start_next_game(self):
        pass

    @abstractmethod
    def get_game_result(self, game_id: int) -> Literal[-1, 0, 1]:
        pass

    def _process_game_result(self, main_agent_id: int, opponent_agent_id: int, score_agent_a: int, score_agent_b: int) -> None:
        """Process the result of a game and update the matchmaking system accordingly.

                Args:
                        main_agent_id (int): id of the main agent
                        opponent_agent_id (int): id of the opponent agent
                        score_agent_a (int): score of the main agent
                        score_agent_b (int): score of the opponent agent
                """
        if main_agent_id == opponent_agent_id:
            return
        if score_agent_a > score_agent_b:
            maxtrix_score = 1
            elo_result = 1
        elif score_agent_a == score_agent_b:
            maxtrix_score = 0.0
            elo_result = 0.5
        else:
            maxtrix_score = -1
            elo_result = 0

        self.get_matchmaker().set_main_agent_id(main_agent_id)
        self.get_matchmaker().update_matchmaking(
            opponent_id=opponent_agent_id,
            matrix_result=maxtrix_score,
            elo_result=elo_result,
        )

    @final
    def snapshot(self, agent_id: int) -> dict[str, Any]:

        # copy the agent instead of only referencing it
        agent = copy.deepcopy(self.get_opponent_pool().get_opponent(agent_id))

        # shrink footprint: drop optimizers, move weights to CPU, drop buffers if present
        if hasattr(agent, "optimizers"):
            agent.optimizers = {}
        if hasattr(agent, "networks"):
            agent.networks.to(torch.device("cpu"))
        if hasattr(agent, "device"):
            agent.device = torch.device("cpu")
        if hasattr(agent, "replay_buffer"):
            agent.replay_buffer = None

        agent._set_model_to_eval()
        # add the agent to the opponent pool and get the new id
        new_opponent_id, clean_payoff_and_elo = self.get_opponent_pool()._add_opponent(agent)

        # get the current elo for the snapshot agent
        current_elo = self.get_matchmaker().get_elo_scorer().get_elo_score(agent_id)

        if clean_payoff_and_elo:
            self.get_matchmaker().get_elo_scorer().remove_agent(agent_id=new_opponent_id)
            self.get_matchmaker().get_payoff_matrix().remove_agent(
                agent_id=new_opponent_id)

        # add a new agent with the current elo to the elo scoring system
        self.get_matchmaker().get_elo_scorer().add_agent(
            agent_id=new_opponent_id, current_elo=current_elo)
        # add a new agent to the payoff matrix
        self.get_matchmaker().get_payoff_matrix().add_agent(agent_id=new_opponent_id)
