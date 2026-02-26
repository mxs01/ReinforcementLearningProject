"""
@fileoverview Elo Scorer for matchmaking based on ELO ratings.
@module league.matchmaking.elo_scorer
@description This module implements an ELO scorer for matchmaking in a league-based training system.
"""

import logging
from typing import Optional


class EloScorer:
    def __init__(self, initial_elo: float = 1000.0, k_factor: float = 32.0) -> None:
        """Module to compute the elo scores for a league based training. The ELO is always computed for both players.

        Args:
            initial_elo (float, optional): Start ELO. Defaults to 1000.0.
            k_factor (float, optional): . Defaults to 32.0.
        """
        self.elo_ratings = {}
        self.initial_elo = initial_elo
        self.k_factor = k_factor

    def compute_score(self, elo_agent_b: int, elo_agent_a: int) -> float:
        """Compute the expected score between two ELO ratings.

        Args:
                elo_agent_b (int): ELO rating of agent B
                elo_agent_a (int): ELO rating of agent A

        Returns:
                float: Expected score of agent A against agent B
        """
        return 1 / (1 + 10 ** ((elo_agent_b - elo_agent_a) / 400))

    def get_elo_score(self, agent_id: int) -> float:
        """Get the ELO score of a specific agent.

        Args:
                agent_id (int): agent id of the specific agent

        Raises:
                RuntimeError: Raised if the agent id is not found in the ELO ratings.

        Returns:
                float: ELO score of the specific agent
        """
        if agent_id not in self.elo_ratings:
            raise RuntimeError(f"Agent id {agent_id} not found in ELO ratings.")
        return self.elo_ratings[agent_id]

    def remove_agent(self, agent_id: int) -> None:
        """Remove an agent from the ELO ratings.

        Args:
            agent_id (int): agent id of the agent to be removed
        """
        if agent_id in self.elo_ratings:
            del self.elo_ratings[agent_id]
        else:
            logging.warning(f"Attempted to remove agent id {agent_id} which is not in ELO ratings.")

    def add_agent(self, agent_id: int, current_elo: Optional[float] = None) -> None:
        """Add a new agent to the ELO ratings with the initial ELO score.

        Args:
                agent_id (int): agent id of the new agent to be added
                current_elo (Optional[float], optional): current ELO score of the new agent, if provided else initial ELO score is used. Defaults to None.
        """
        if agent_id in self.elo_ratings:
            logging.warning(f"Agent id {agent_id} is already in ELO ratings.")
        else:
            if current_elo is not None:
                self.elo_ratings[agent_id] = current_elo
            else:
                self.elo_ratings[agent_id] = self.initial_elo

    def update_elo(self, agent_id: int, opponent_id: int, result_score: float) -> None:
        """Update the ELO ratings of the agent and opponent based on the match result.

        Args:
                        agent_id (int): agent id of the main agent
                        opponent_id (int): agent id of the opponent agent
                        result_score (float): Result score from the perspective of the main agent (1.0 for win, 0.5 for draw, 0.0 for loss)

        Raises:
                        RuntimeError: Raised if the main agent id is not found in the ELO ratings.
                        RuntimeError: Raised if the opponent agent id is not found in the ELO ratings.
        """
        if agent_id not in self.elo_ratings:
            raise RuntimeError(f"Agent id {agent_id} not found in ELO ratings.")

        if opponent_id not in self.elo_ratings:
            raise RuntimeError(f"Opponent id {opponent_id} not found in ELO ratings.")

        old_elo = self.elo_ratings[agent_id]
        old_opponent_elo = self.elo_ratings[opponent_id]

        agent_actual_result = result_score
        opponent_actual_result = 1 - agent_actual_result

        expected_score_agent = self.compute_score(old_opponent_elo, old_elo)
        expected_score_opponent = 1 - expected_score_agent

        new_elo_agent = old_elo + self.k_factor * (agent_actual_result - expected_score_agent)
        new_elo_opponent = old_opponent_elo + self.k_factor * (opponent_actual_result - expected_score_opponent)
        self.elo_ratings[agent_id] = new_elo_agent
        self.elo_ratings[opponent_id] = new_elo_opponent

    def get_max_elo_id(self) -> int:
        """Get the agent id with the maximum ELO score.

        Returns:
                int: Agent id with the maximum ELO score
        """
        return max(self.elo_ratings, key=lambda agent_id: self.elo_ratings[agent_id])

    def get_most_similar_elo_id(self, agent_id: int) -> tuple[int, int]:
        """Get the agent id with the most similar ELO score to the given agent id.

        Args:
                agent_id (int): agent id of the reference agent

        Raises:
                RuntimeError: Raised if the main agent id is not found in the ELO ratings.
                RuntimeError: Raised if there are not enough agents in the ELO ratings to find a similar opponent.

        Returns:
                tuple[int,int]: agent id, agent id of the most similar opponent
        """
        if agent_id not in self.elo_ratings:
            raise RuntimeError(f"Agent id {agent_id} not found in ELO ratings.")
        if len(self.elo_ratings) < 2:
            raise RuntimeError("Not enough agents in ELO ratings to find a similar opponent.")
        target_elo = self.elo_ratings[agent_id]
        return agent_id, min(self.elo_ratings, key=lambda other_id: abs(self.elo_ratings[other_id] - target_elo) if other_id != agent_id else float("inf"))
