"""
@fileoverview: This module defines the Abstract Interface for the orchestrator interface of the league system.
@module: league.orchestrator.base
@description: This module contains the abstract base class for the orchestrator used in league-based training.
"""

from typing import final

import copy
import torch

from league.matchmaking import AbstractMatchmaker
from league.opponent_pool import OpponentPool


class Orchestrator:
    def __init__(self, opponent_pool: OpponentPool, matchmaker: AbstractMatchmaker) -> None:
        self._opponent_pool = opponent_pool
        self._matchmaker = matchmaker

    @final
    def get_matchmaker(self) -> AbstractMatchmaker:
        return self._matchmaker

    @final
    def get_opponent_pool(self) -> OpponentPool:
        return self._opponent_pool

    def _process_game_result(self, main_agent_id: int, opponent_agent_id: int, winner: int | None) -> None:
        """Process the result of a game and update the matchmaking system accordingly.

        Args:
                main_agent_id (int): id of the main agent
                opponent_agent_id (int): id of the opponent agent
                winner (int | None): environment winner flag (1 = main wins, -1 = opponent wins, 0/None = draw)
        """
        if main_agent_id == opponent_agent_id:
            return
        if winner == 1:
            matrix_score = 1
            elo_result = 1
        elif winner == -1:
            matrix_score = -1
            elo_result = 0
        else:
            # draw or None
            matrix_score = 0
            elo_result = 0.5

        self.get_matchmaker().update_matchmaking(
            agent_id=main_agent_id,
            opponent_id=opponent_agent_id,
            matrix_result=matrix_score,
            elo_result=elo_result,
        )

    @final
    def snapshot(self, agent_id: int) -> None:
        # copy the agent instead of only referencing it
        agent = copy.deepcopy(self.get_opponent_pool().get_opponent(agent_id))

        # shrink the memory footprint of the snapshot agent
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
        payoff_matrix = self.get_matchmaker().get_payoff_matrix()
        new_opponent_id, clean_payoff_and_elo = self.get_opponent_pool().add_agent(
            agent, payoff_matrix=payoff_matrix
        )

        # get the current elo for the snapshot agent
        current_elo = self.get_matchmaker().get_elo_scorer().get_elo_score(agent_id)

        if clean_payoff_and_elo:
            self.get_matchmaker().get_elo_scorer().remove_agent(agent_id=new_opponent_id)
            self.get_matchmaker().get_payoff_matrix().remove_agent(agent_id=new_opponent_id)

        # add a new agent with the current elo to the elo scoring system
        self.get_matchmaker().get_elo_scorer().add_agent(agent_id=new_opponent_id, current_elo=current_elo)
        # add a new agent to the payoff matrix
        self.get_matchmaker().get_payoff_matrix().add_agent(agent_id=new_opponent_id)
