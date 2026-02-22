"""
@fileoverview: This module defines the Payoff matrix for the different strategies in a league setting.
@module: league.payoff_matrix
@description: This module contains the payoff matrix which contains detailed win ratios of the opponents in the opponent pool with the main agent. This is necessary because air hockey is an intransitive game.
                          Intransitive:= A wins against B, B wins against C, but C wins against A.
"""

from typing import Literal, final
import numpy as np
import random


class PayOffMatrix:
    def __init__(self, opponent_pool_size: int, pfsp_weighting_in_pct: float = 0.8, weak_opp_weighting_in_pct: float = 0.2) -> None:
        self.opponent_pool_size = opponent_pool_size

        assert pfsp_weighting_in_pct + \
            weak_opp_weighting_in_pct == 1.0, "The sum of all weighting percentages must be 1.0"
        self.main_agent_matrix_idx = None

        self.pfsp_weighting_in_pct = pfsp_weighting_in_pct
        self.weak_opp_weighting_in_pct = weak_opp_weighting_in_pct

        self.agent_id_to_matrix_idx = {}
        self.matrix_idx_to_agent_id = {}

        #         # opponent_pool_size already includes the main policy; allocate a square payoff matrix
        self.counts = np.zeros(
            (opponent_pool_size, opponent_pool_size, 3), dtype=int)

        # list of free slots in the payoff matrix
        self.free_slots = list(range(0, opponent_pool_size))

    @final
    def _clear_matrix_entries_for_agent(self, matrix_idx: int) -> None:
        """Helper function to reset entries for a specific opponent

        Args:
            matrix_idx (int): Index of the agent in the payoff matrix
        """
        self.counts[matrix_idx, :, :] = 0
        self.counts[:, matrix_idx, :] = 0

    @final
    def assign_agent_id(self, agent_id: int) -> int:
        """Assigns an agent id to a matrix index.

        Args:
            agent_id (int): The agent id to assign.

        Returns:
            int: The matrix index assigned to the agent id.
        """
        if agent_id in self.agent_id_to_matrix_idx:
            return self.agent_id_to_matrix_idx[agent_id]

        if not self.free_slots:
            raise ValueError("No free slots available in the payoff matrix.")

        matrix_idx = self.free_slots.pop(0)
        self.agent_id_to_matrix_idx[agent_id] = matrix_idx
        self.matrix_idx_to_agent_id[matrix_idx] = agent_id

        self._clear_matrix_entries_for_agent(matrix_idx)

        return matrix_idx

    @final
    def _remove_pruned_agent(self, pruned_agent_id: int) -> None:
        """Remove a pruned agent from the payoff matrix.

        Args:
            pruned_agent_id (int): ID of the pruned agent
        """
        matrix_idx = self.agent_id_to_matrix_idx[pruned_agent_id]

        # remove the mappings
        del self.agent_id_to_matrix_idx[pruned_agent_id]
        del self.matrix_idx_to_agent_id[matrix_idx]

        # add the new free slot to the list
        self.free_slots.append(matrix_idx)

    @final
    def set_main_agent(self, agent_id: int) -> None:
        """Explicitly set which agent is the main agent for PFSP sampling.

        Args:
            agent_id: The agent ID that should be treated as the main agent.
        """
        if agent_id not in self.agent_id_to_matrix_idx:
            raise ValueError(
                f"Agent {agent_id} is not registered in the payoff matrix.")
        self.main_agent_matrix_idx = self.agent_id_to_matrix_idx[agent_id]

    @final
    def add_agent(self, agent_id: int) -> None:
        """Add a new agent to the payoff matrix.

        Args:
            agent_id: The ID of the agent to add
        """
        # assign_agent_id handles the actual addition
        self.assign_agent_id(agent_id)

    @final
    def remove_agent(self, agent_id: int) -> None:
        """Remove an agent from the payoff matrix.

        Args:
            agent_id: The ID of the agent to remove
        """
        if agent_id in self.agent_id_to_matrix_idx:
            self._remove_pruned_agent(agent_id)

    def update_payoff(self, main_agent_id: int, opponent_id: int, result: Literal[1, 0, -1]) -> None:
        """update the payoff matrix after a finished game.

        Args:
            main_policy (int): Index of the main policy
            opponent_id (int): Id of the opponent policy
            result (Literal[1,0,-1]): Result of the game (1 = main win, 0 = draw, -1 = main loss)
        """
        idx_main = self.assign_agent_id(main_agent_id)
        idx_opp = self.assign_agent_id(opponent_id)

        if result == 1:
            self.counts[idx_main, idx_opp, 0] += 1
            self.counts[idx_opp, idx_main, 2] += 1
        elif result == 0:
            self.counts[idx_main, idx_opp, 1] += 1
            self.counts[idx_opp, idx_main, 1] += 1
        elif result == -1:
            self.counts[idx_main, idx_opp, 2] += 1
            self.counts[idx_opp, idx_main, 0] += 1
        else:
            raise ValueError(
                "Invalid result value. Must be 1 (win), 0 (draw), or -1 (loss).")

    @property
    def win_ratio_matrix(self) -> np.ndarray:
        """Get the win ratio matrix for all agents.

        Returns:
            np.ndarray: Matrix of win ratios for each agent pair.
        """
        wins = self.counts[:, :, 0]
        draws = self.counts[:, :, 1]
        losses = self.counts[:, :, 2]
        total_games = wins + draws + losses

        win_score = wins + 0.5 * draws

        # If no games have been played, return 0.0 (unknown performance)
        return np.divide(win_score, total_games, out=np.full_like(win_score, 0.0), where=total_games != 0)

    def get_win_ratio(self, main_agent_id: int, opponent_id: int) -> float:
        """Utility method to get the main agent and another agent.

        Args:
            main_agent_id (int): main agent id
            opponent_id (int): opponent id

        Raise:
            ValueError: If either the main agent or opponent is not registered in the payoff matrix.

        Returns:
            float: win ratio of main agent against opponent
        """
        idx_main = self.assign_agent_id(main_agent_id)
        idx_opp = self.assign_agent_id(opponent_id)

        if idx_main not in self.agent_id_to_matrix_idx.values():
            raise ValueError(
                f"Main agent id {main_agent_id} is not registered in the payoff matrix.")
        if idx_opp not in self.agent_id_to_matrix_idx.values():
            raise ValueError(
                f"Opponent id {opponent_id} is not registered in the payoff matrix.")

        return float(self.win_ratio_matrix[idx_main, idx_opp])

    @final
    def sample_match(self) -> tuple[int, int]:
        """Sample a match from the opponent pool based on payoff matrix

        Raises:
            RuntimeError: If the main agent is not set in the payoff matrix.
            RuntimeError: If there are not enough opponents registered in the payoff matrix to sample a match

        Returns:
            tuple[int, int]: id of main agent, id of sampled opponent
        """
        if self.main_agent_matrix_idx is None or self.main_agent_matrix_idx not in self.matrix_idx_to_agent_id:
            raise RuntimeError(
                "Main agent is not set in the payoff matrix. You need to run update_payoff at least once before sampling.")

        if len(self.matrix_idx_to_agent_id) <= 1:
            raise RuntimeError(
                "No opponents available for sampling. At least 2 agents must be registered.")

        sampled = random.random()
        if sampled < self.weak_opp_weighting_in_pct:
            agent = self._sample_weak_opponent()
        else:
            agent = self._sample_pfsp_opponent()
        return self.matrix_idx_to_agent_id[self.main_agent_matrix_idx], self.matrix_idx_to_agent_id[agent]

    def _sample_pfsp_opponent(self) -> int:
        """Sample a opponent based on PFSP sampling. This is more efficient than just doing self learning, because it trains on all previous self play agents weighted by the main agents failure rate.

        Returns:
            int: matrix idx of the sampled opponent.
        """
        win_ratios = self.win_ratio_matrix[self.main_agent_matrix_idx, :]

        sampling_probabilities = np.square(1 - win_ratios)

        # set probability of main agent to 0
        sampling_probabilities[self.main_agent_matrix_idx] = 0.0

        # set probabilities of free slots to 0
        if self.free_slots:
            sampling_probabilities[list(self.free_slots)] = 0.0

        total = np.sum(sampling_probabilities)
        if total == 0:
            sampling_probabilities = np.ones_like(sampling_probabilities)
            sampling_probabilities[self.main_agent_matrix_idx] = 0.0
            if self.free_slots:
                sampling_probabilities[list(self.free_slots)] = 0.0
            total = np.sum(sampling_probabilities)

        if total > 0:
            sampling_probabilities /= total
        else:
            return np.random.choice(self.opponent_pool_size)
        return np.random.choice(a=self.opponent_pool_size, p=sampling_probabilities)

    def _sample_weak_opponent(self) -> int:
        """Sample weak opponent to prevent catastrophic forgetting.

        Returns:
            int: matrix idx of the sampled weak opponent.
        """
        win_ratios = self.win_ratio_matrix[self.main_agent_matrix_idx, :]

        indices_of_weak_opponents = np.where(win_ratios >= 0.6)[0]

        indices_of_weak_opponents = indices_of_weak_opponents[
            indices_of_weak_opponents != self.main_agent_matrix_idx]

        if len(indices_of_weak_opponents) == 0:
            # otherwise sample any opponent except the main agent and free slots
            return random.choice([i for i in range(self.opponent_pool_size) if i != self.main_agent_matrix_idx and i not in self.free_slots])

        return random.choice(indices_of_weak_opponents.tolist())

    def get_winrate_main_vs(self, opponent_id: int) -> float | None:
        """Utility method to get the win rate between main and opponent.

        Args:
            opponent_id (int): opponent id

        Returns:
            float | None: win rate of main agent vs opponent, or None if no games played or opponent not registered
        """
        if self.main_agent_matrix_idx is None:
            return None
        if opponent_id not in self.agent_id_to_matrix_idx:
            return None

        i = self.main_agent_matrix_idx
        j = self.agent_id_to_matrix_idx[opponent_id]
        wins = float(self.counts[i, j, 0])
        draws = float(self.counts[i, j, 1])
        losses = float(self.counts[i, j, 2])
        n = wins + draws + losses
        if n <= 0:
            return None
        return (wins + 0.5 * draws) / n

    def list_opponents_with_wr(self) -> list[tuple[int, float]]:
        """List all opponents, with at least a single game

        Returns:
            list[tuple[int, float]]: list of (opponent_id, winrate) for all opponents with at least one game played against the main agent.
        """
        res: list[tuple[int, float]] = []
        if self.main_agent_matrix_idx is None:
            return res
        main_id = self.matrix_idx_to_agent_id.get(self.main_agent_matrix_idx)
        for opp_id in list(self.agent_id_to_matrix_idx.keys()):
            if opp_id == main_id:
                continue
            wr = self.get_winrate_main_vs(opp_id)
            if wr is not None:
                res.append((opp_id, wr))
        return res
