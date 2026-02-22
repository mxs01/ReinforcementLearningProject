"""
@fileoverview: Concrete implementation of an opponent pool in a league setting.
@module: league.opponent_pool.opponent_pool
@description: This module defines the OpponentPool class, a concrete implementation for managing opponents used in league-based training.
"""

from __future__ import annotations

import logging
from typing import Optional, final

import numpy as np

from agents.base import AbstractAgent

from league.matchmaking import PayOffMatrix


class OpponentPool:
    def __init__(self, max_pool_size: int) -> None:
        """Opponent pool used to train a multi-agent RL system

        Args:
            max_pool_size (int): max agents buffer to sample from
        """
        self.max_pool_size = max_pool_size

        self.agents: dict[int, AbstractAgent] = {}
        self._agents_ids: list[int] = []

        self.available_ids = set(range(max_pool_size))

        self.milestones: set[int] = set()
        # Agents that should never be removed
        # very important to keep weak and strong bot in the pool to prevent forgetting.
        self.never_delete: set[int] = set()

    @final
    def get_opponent(self, agent_id: int) -> AbstractAgent:
        """Getter for an agent in the pool

        Args:
            agent_id (int): agent id

        Raises:
            RuntimeError: If the agent is not in the opponent pool

        Returns:
            AbstractAgent: agent instance
        """
        if agent_id not in self._agents_ids:
            raise RuntimeError(
                f"Agent id {agent_id} not found in opponent pool.")
        return self.agents[agent_id]

    @final
    def get_agent_ids(self) -> list[int]:
        """Getter for all agent ids in the pool

        Returns:
            list[int]: list of agent ids
        """
        return list(self._agents_ids)

    @final
    def add_agent(
        self,
        opponent: AbstractAgent,
        is_milestone: bool = False,
        never_delete: bool = False,
        payoff_matrix: Optional[PayOffMatrix] = None,
    ) -> tuple[int, bool]:
        """Add an opponent to the OpponentPool

        Args:
            opponent (AbstractAgent): new agent
            is_milestone (bool, optional): flag if it is a milestone opponent. Defaults to False.
            never_delete (bool, optional): flag if agent should never be removed. Defaults to False.
            payoff_matrix: Optional PayOffMatrix used for redundancy-based pruning.

        Returns:
            tuple[int, bool]: new assigned id, flag if we need to clean the payoff matrix + elo score.
        """
        clean_payoff_matrix_and_elo = False
        if len(self.agents) >= self.max_pool_size:
            self._prune_opponents(payoff_matrix=payoff_matrix)
            clean_payoff_matrix_and_elo = True

        new_agent_id = min(self.available_ids)
        self.available_ids.remove(new_agent_id)
        self.agents[new_agent_id] = opponent
        self._agents_ids.append(new_agent_id)
        if is_milestone:
            self.milestones.add(new_agent_id)
        if never_delete:
            self.never_delete.add(new_agent_id)

        return new_agent_id, clean_payoff_matrix_and_elo

    @final
    def _prune_opponents(self, payoff_matrix: Optional[PayOffMatrix] = None) -> int:
        """Prune opponents from the pool using redundancy-based selection.

        When a payoff matrix is available, computes cosine similarity of
        win-rate row vectors among pruning candidates and removes the member
        of the most-similar pair that has played more total games (i.e. the
        "older" duplicate whose behavioral niche is already covered by the
        other member). This preserves diversity far better than FIFO.

        Falls back to removing the oldest candidate when the payoff matrix
        is unavailable or all similarities are zero.

        Priority for removal (lowest to highest protection):
        1. Non-milestone, non-never_delete agents (first to be removed)
        2. Milestone agents (protected, but can be removed if no other option)
        3. never_delete agents (never removed)

        Returns:
            int: The id of the removed agent.

        Raises:
            RuntimeError: If all agents are marked as never_delete.
        """
        # First try: non-milestone, non-never_delete agents
        candidates = [
            agent_id for agent_id in self._agents_ids if agent_id not in self.milestones and agent_id not in self.never_delete]

        if not candidates:
            # Second try: milestone agents (but not never_delete)
            candidates = [
                agent_id for agent_id in self._agents_ids if agent_id in self.milestones and agent_id not in self.never_delete]
            if not candidates:
                raise RuntimeError(
                    "Cannot prune opponent pool: all agents are marked as never_delete. Increase max_pool_size or reduce never_delete agents.")

        deleted_agent_id = self._select_most_redundant(
            candidates, payoff_matrix)

        if deleted_agent_id in self.milestones:
            self.milestones.remove(deleted_agent_id)

        self.agents.pop(deleted_agent_id)
        self._agents_ids.remove(deleted_agent_id)
        self.available_ids.add(deleted_agent_id)
        logging.info(
            f"Pruned agent {deleted_agent_id} from opponent pool (redundancy-based)")
        return deleted_agent_id

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """utility function to compute cosine similarity between two vectors

        Args:
            a (np.ndarray): vector 1
            b (np.ndarray): vector 2

        Returns:
            float: cosine similarity between a and b
        """
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

    def _select_most_redundant(self, candidates: list[int], payoff_matrix: Optional[PayOffMatrix]) -> int:
        """Select the agent to prune if, no free spaces are available. We are using cosine similarity to find 
        a promising candidate. If none can't be deleted, we use the oldest agent, which is not in self.never_delete.
        

        Args:
            candidates (list[int]): list of candidate agent ids to consider for pruning
            payoff_matrix (Optional[PayOffMatrix]): payoff matrix to use for similarity computation

        Returns:
            int: the id of the agent selected for pruning
        """
        if len(candidates) == 1 or payoff_matrix is None:
            return candidates[0]

        try:
            win_ratio = payoff_matrix.win_ratio_matrix  # full NxN matrix
        except Exception:
            return candidates[0]

        # Build win-rate row vectors for each candidate
        rows: dict[int, np.ndarray] = {}
        for cid in candidates:
            if cid in payoff_matrix.agent_id_to_matrix_idx:
                midx = payoff_matrix.agent_id_to_matrix_idx[cid]
                rows[cid] = win_ratio[midx, :]
            else:
                rows[cid] = np.zeros(win_ratio.shape[1])

        # Total games played per candidate (for tie-breaking)
        total_games: dict[int, int] = {}
        for cid in candidates:
            if cid in payoff_matrix.agent_id_to_matrix_idx:
                midx = payoff_matrix.agent_id_to_matrix_idx[cid]
                total_games[cid] = int(payoff_matrix.counts[midx, :, :].sum())
            else:
                total_games[cid] = 0

        # Find the most similar pair
        best_sim = -1.0
        best_pair: Optional[tuple[int, int]] = None
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                ci, cj = candidates[i], candidates[j]
                sim = self._cosine_similarity(rows[ci], rows[cj])
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (ci, cj)

        if best_pair is None or best_sim <= 0.0:
            # No meaningful similarity — fall back to oldest
            return candidates[0]

        # Remove the member of the most-similar pair with more games played
        # (the "older duplicate" whose niche is already covered)
        ci, cj = best_pair
        return ci if total_games.get(ci, 0) >= total_games.get(cj, 0) else cj
