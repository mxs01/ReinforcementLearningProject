"""P4: League internals edge case tests.

Covers untested code paths in OpponentPool (cosine similarity, redundancy
selection), PayOffMatrix (clear, remove, get_win_ratio), Orchestrator
(hasattr guards), EloScorer (max elo edge cases), LeagueWorker (no-role
episode, env=None close), RoleWrapper (loss branch, snapshot counter reset),
and AbstractMatchmaker (set_main_agent_id side-effect).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from league.opponent_pool.opponent_pool import OpponentPool
from league.matchmaking.payoff_matrix import PayOffMatrix
from league.matchmaking.elo_scorer import EloScorer
from league.matchmaking.matchmaker import ClassicMatchmaker
from league.orchestrator.base import Orchestrator
from league.orchestrator.league_worker import LeagueWorker
from league.orchestrator.role_wrapper import (
    AgentRole,
    MainAgentRole,
    MainExploiterRole,
    LeagueExploiterRole,
)


# ============================================================================
# OpponentPool._cosine_similarity
# ============================================================================


class TestCosineSimilarity:
    """Direct tests for the static _cosine_similarity method."""

    def test_identical_vectors(self) -> None:
        a = np.array([1.0, 2.0, 3.0])
        assert OpponentPool._cosine_similarity(a, a) == pytest.approx(1.0)

    def test_orthogonal_vectors(self) -> None:
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert OpponentPool._cosine_similarity(a, b) == pytest.approx(0.0)

    def test_zero_vector_a(self) -> None:
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 2.0])
        assert OpponentPool._cosine_similarity(a, b) == 0.0

    def test_zero_vector_b(self) -> None:
        a = np.array([1.0, 2.0])
        b = np.array([0.0, 0.0])
        assert OpponentPool._cosine_similarity(a, b) == 0.0

    def test_both_zero_vectors(self) -> None:
        a = np.zeros(3)
        assert OpponentPool._cosine_similarity(a, a) == 0.0

    def test_opposite_vectors(self) -> None:
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert OpponentPool._cosine_similarity(a, b) == pytest.approx(-1.0)

    def test_proportional_vectors(self) -> None:
        """Parallel vectors with different magnitude still have cosine sim = 1."""
        a = np.array([1.0, 2.0])
        b = np.array([10.0, 20.0])
        assert OpponentPool._cosine_similarity(a, b) == pytest.approx(1.0)


# ============================================================================
# OpponentPool._select_most_redundant
# ============================================================================


class TestSelectMostRedundant:
    """Tests for the redundancy-based pruning selection logic."""

    def _make_pool(self, size: int = 10) -> OpponentPool:
        return OpponentPool(max_pool_size=size)

    def test_single_candidate_returns_it(self) -> None:
        """Only one candidate → return it immediately."""
        pool = self._make_pool()
        result = pool._select_most_redundant(candidates=[5], payoff_matrix=None)
        assert result == 5

    def test_no_payoff_matrix_returns_first(self) -> None:
        """No payoff matrix → fallback to oldest (first candidate)."""
        pool = self._make_pool()
        result = pool._select_most_redundant(candidates=[3, 7, 1], payoff_matrix=None)
        assert result == 3

    def test_payoff_matrix_exception_returns_first(self) -> None:
        """If win_ratio_matrix raises, fallback to oldest."""
        pool = self._make_pool()
        pm = MagicMock()
        pm.win_ratio_matrix = property(lambda self: (_ for _ in ()).throw(RuntimeError("fail")))
        # Use a side_effect on the property
        type(pm).win_ratio_matrix = property(lambda self: (_ for _ in ()).throw(RuntimeError("fail")))

        result = pool._select_most_redundant(candidates=[3, 7], payoff_matrix=pm)
        assert result == 3

    def test_redundant_pair_removes_one_with_more_games(self) -> None:
        """Among a redundant pair, the member with more total games is removed."""
        pool = self._make_pool(size=5)
        pm = PayOffMatrix(opponent_pool_size=5)

        # Register agents 0, 1, 2
        pm.add_agent(0)
        pm.add_agent(1)
        pm.add_agent(2)
        pm.set_main_agent(0)

        # Both agent 1 and 2 have similar win patterns against agent 0
        # Agent 1: played 10 games (all wins)
        for _ in range(10):
            pm.update_payoff(1, 0, result=1)
        # Agent 2: played 2 games (all wins)  -- same pattern but fewer games
        for _ in range(2):
            pm.update_payoff(2, 0, result=1)

        result = pool._select_most_redundant(candidates=[1, 2], payoff_matrix=pm)
        # Agent 1 has more games → should be pruned
        assert result == 1

    def test_no_positive_similarity_returns_oldest(self) -> None:
        """When all pairwise similarities are ≤ 0, fallback to oldest candidate."""
        pool = self._make_pool(size=5)
        pm = PayOffMatrix(opponent_pool_size=5)

        pm.add_agent(0)
        pm.add_agent(1)
        pm.add_agent(2)
        pm.set_main_agent(0)

        # No games played → all win_ratio vectors are zero → cosine sim = 0
        result = pool._select_most_redundant(candidates=[1, 2], payoff_matrix=pm)
        assert result == 1  # oldest

    def test_candidate_not_in_payoff_matrix(self) -> None:
        """Candidate agent_id not in payoff matrix → gets zero vector."""
        pool = self._make_pool(size=5)
        pm = PayOffMatrix(opponent_pool_size=5)

        pm.add_agent(0)
        pm.add_agent(1)
        pm.set_main_agent(0)

        # Candidate 99 is not registered in payoff matrix
        # Should not crash, should fallback gracefully
        result = pool._select_most_redundant(candidates=[1, 99], payoff_matrix=pm)
        # Both have zero similarity (99 has zero vector) → oldest = 1
        assert result == 1


# ============================================================================
# PayOffMatrix edge cases
# ============================================================================


class TestPayOffMatrixInternals:
    """Tests for internal PayOffMatrix methods not covered elsewhere."""

    def test_clear_matrix_entries_zeros_row_and_column(self) -> None:
        """_clear_matrix_entries_for_agent zeros out the correct row and column."""
        pm = PayOffMatrix(opponent_pool_size=3)
        pm.add_agent(0)
        pm.add_agent(1)

        # Record some games
        pm.update_payoff(0, 1, result=1)
        pm.update_payoff(0, 1, result=1)
        idx_0 = pm.agent_id_to_matrix_idx[0]

        assert pm.counts[idx_0, :, :].sum() > 0

        pm._clear_matrix_entries_for_agent(idx_0)

        assert pm.counts[idx_0, :, :].sum() == 0
        assert pm.counts[:, idx_0, :].sum() == 0

    def test_remove_pruned_agent_frees_slot(self) -> None:
        """_remove_pruned_agent cleans mappings and returns slot to free_slots."""
        pm = PayOffMatrix(opponent_pool_size=3)
        pm.add_agent(10)

        idx = pm.agent_id_to_matrix_idx[10]
        assert idx not in pm.free_slots

        pm._remove_pruned_agent(10)

        assert 10 not in pm.agent_id_to_matrix_idx
        assert idx not in pm.matrix_idx_to_agent_id
        assert idx in pm.free_slots

    def test_get_win_ratio_auto_registers(self) -> None:
        """get_win_ratio auto-registers agents that aren't yet in the matrix."""
        pm = PayOffMatrix(opponent_pool_size=5)
        # Neither agent registered yet
        ratio = pm.get_win_ratio(100, 200)
        assert ratio == 0.0
        # Both should now be registered
        assert 100 in pm.agent_id_to_matrix_idx
        assert 200 in pm.agent_id_to_matrix_idx

    def test_win_ratio_matrix_no_games_all_zeros(self) -> None:
        """win_ratio_matrix returns all zeros when no games have been played."""
        pm = PayOffMatrix(opponent_pool_size=3)
        pm.add_agent(0)
        pm.add_agent(1)
        assert pm.win_ratio_matrix.sum() == 0.0

    def test_pfsp_weighting_assertion_fails(self) -> None:
        """Weights that don't sum to 1.0 raise AssertionError."""
        with pytest.raises(AssertionError, match="sum"):
            PayOffMatrix(opponent_pool_size=3, pfsp_weighting_in_pct=0.5, weak_opp_weighting_in_pct=0.3)

    def test_sample_match_no_main_agent_raises(self) -> None:
        """sample_match without setting main agent raises RuntimeError."""
        pm = PayOffMatrix(opponent_pool_size=3)
        pm.add_agent(0)
        pm.add_agent(1)
        with pytest.raises(RuntimeError, match="Main agent is not set"):
            pm.sample_match()

    def test_sample_match_single_agent_raises(self) -> None:
        """sample_match with only 1 registered agent raises RuntimeError."""
        pm = PayOffMatrix(opponent_pool_size=3)
        pm.add_agent(0)
        pm.set_main_agent(0)
        with pytest.raises(RuntimeError, match="No opponents available"):
            pm.sample_match()


# ============================================================================
# EloScorer edge cases
# ============================================================================


class TestEloScorerEdgeCases:
    """Edge cases for EloScorer not covered by existing tests."""

    def test_get_max_elo_id_single_agent(self) -> None:
        """get_max_elo_id with a single agent returns that agent."""
        elo = EloScorer()
        elo.add_agent(42, current_elo=1500.0)
        assert elo.get_max_elo_id() == 42

    def test_get_max_elo_id_tied_agents(self) -> None:
        """get_max_elo_id with tied agents returns one of them."""
        elo = EloScorer(initial_elo=1000.0)
        elo.add_agent(1)
        elo.add_agent(2)
        # Both at 1000 → either is acceptable
        assert elo.get_max_elo_id() in {1, 2}

    def test_get_most_similar_three_agents(self) -> None:
        """get_most_similar_elo_id picks closest among three distinct ratings."""
        elo = EloScorer()
        elo.add_agent(1, current_elo=1000.0)
        elo.add_agent(2, current_elo=1100.0)
        elo.add_agent(3, current_elo=2000.0)
        _, closest = elo.get_most_similar_elo_id(1)
        assert closest == 2  # 1100 is closer to 1000 than 2000

    def test_compute_score_symmetric(self) -> None:
        """Expected scores sum to 1.0 for any two ELO ratings."""
        elo = EloScorer()
        score_a = elo.compute_score(1200, 1000)
        score_b = elo.compute_score(1000, 1200)
        assert score_a + score_b == pytest.approx(1.0)

    def test_update_elo_loss_lowers_rating(self) -> None:
        """A loss should lower the agent's rating."""
        elo = EloScorer(initial_elo=1000.0)
        elo.add_agent(1)
        elo.add_agent(2)
        elo.update_elo(1, 2, result_score=0.0)  # Agent 1 loses
        assert elo.get_elo_score(1) < 1000.0
        assert elo.get_elo_score(2) > 1000.0


# ============================================================================
# Orchestrator.snapshot hasattr guards
# ============================================================================


class TestOrchestratorSnapshotHasattrGuards:
    """Test that snapshot handles agents missing optional attributes."""

    def test_snapshot_agent_without_optional_attrs(self) -> None:
        """Agent missing optimizers/networks/device/replay_buffer doesn't crash."""

        # Create an agent-like object with no optional attributes
        class MinimalAgent:
            def _set_model_to_eval(self) -> None:
                pass

        agent = MinimalAgent()

        pool = MagicMock()
        pool.get_opponent.return_value = agent
        pool.add_agent.return_value = (5, False)

        elo_scorer = MagicMock()
        elo_scorer.get_elo_score.return_value = 1000.0

        payoff_matrix = MagicMock()
        matchmaker = MagicMock()
        matchmaker.get_payoff_matrix.return_value = payoff_matrix
        matchmaker.get_elo_scorer.return_value = elo_scorer

        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        with patch("league.orchestrator.base.copy.deepcopy") as mock_deepcopy:
            snapshot = MinimalAgent()
            mock_deepcopy.return_value = snapshot
            # Should not raise despite missing optimizers, networks, device, replay_buffer
            orch.snapshot(agent_id=1)

        # Verify registration still happened
        elo_scorer.add_agent.assert_called_once_with(agent_id=5, current_elo=1000.0)
        payoff_matrix.add_agent.assert_called_once_with(agent_id=5)

    def test_snapshot_agent_with_partial_attrs(self) -> None:
        """Agent with only some optional attributes still works."""

        class PartialAgent:
            def __init__(self):
                self.optimizers = {"a": "b"}
                # No networks, device, or replay_buffer

            def _set_model_to_eval(self) -> None:
                pass

        agent = PartialAgent()

        pool = MagicMock()
        pool.get_opponent.return_value = agent
        pool.add_agent.return_value = (7, False)

        elo_scorer = MagicMock()
        elo_scorer.get_elo_score.return_value = 1000.0

        payoff_matrix = MagicMock()
        matchmaker = MagicMock()
        matchmaker.get_payoff_matrix.return_value = payoff_matrix
        matchmaker.get_elo_scorer.return_value = elo_scorer

        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        with patch("league.orchestrator.base.copy.deepcopy") as mock_deepcopy:
            snapshot = PartialAgent()
            mock_deepcopy.return_value = snapshot
            orch.snapshot(agent_id=1)

        # optimizers should have been cleared
        assert snapshot.optimizers == {}


# ============================================================================
# LeagueWorker edge cases
# ============================================================================


class TestLeagueWorkerEdgeCases:
    """Edge cases for LeagueWorker."""

    def test_run_episode_no_role_skips_stats_and_snapshot(self) -> None:
        """When role=None, no stats are updated and no snapshot is taken."""
        main_agent = MagicMock()
        main_agent.select_action.return_value = np.zeros(4)
        opponent_agent = MagicMock()
        opponent_agent.select_action.return_value = np.zeros(4)

        env = MagicMock()
        env.reset.return_value = (np.zeros(18), {})
        env.obs_agent_two.return_value = np.zeros(18)
        env.step.return_value = (np.zeros(18), 1.0, True, False, {"winner": 1})
        env.get_reward_agent_two.return_value = 0.0
        env.get_info_agent_two.return_value = {}

        pool = MagicMock()
        pool.get_opponent.side_effect = [main_agent, opponent_agent]

        matchmaker = MagicMock()
        matchmaker.sample_opponent.return_value = (1, 2)

        orch = MagicMock()
        orch.get_opponent_pool.return_value = pool
        orch.get_matchmaker.return_value = matchmaker

        worker = LeagueWorker(env=env, orchestrator=orch, role=None, action_repeats=1)
        result = worker.run_episode(agent_id=1)

        assert result["snapshot_taken"] is False
        # _process_game_result should still be called even without a role
        orch._process_game_result.assert_called_once()

    def test_close_when_env_is_none(self) -> None:
        """close() when env is None should not raise."""
        orch = MagicMock()
        worker = LeagueWorker(env=None, orchestrator=orch, role=None)
        # Should not raise
        worker.close()

    def test_reset_exploiter_stats_non_exploiter_role(self) -> None:
        """reset_exploiter_stats with non-MainExploiterRole is a no-op."""
        role = MainAgentRole(agent_id=1)
        role.update_stats("win")

        orch = MagicMock()
        worker = LeagueWorker(env=MagicMock(), orchestrator=orch, role=role)
        worker.reset_exploiter_stats()

        # MainAgentRole stats should be unchanged
        assert role.games_played == 1
        assert role.wins == 1

    def test_action_repeats_accumulate_rewards(self) -> None:
        """Verify action_repeats=3 accumulates rewards from 3 sub-steps."""
        main_agent = MagicMock()
        main_agent.select_action.return_value = np.zeros(4)
        opponent_agent = MagicMock()
        opponent_agent.select_action.return_value = np.zeros(4)

        env = MagicMock()
        env.reset.return_value = (np.zeros(18), {})
        env.obs_agent_two.return_value = np.zeros(18)

        # 3 sub-steps of reward 1.0 each, then terminate
        step_returns = [
            (np.zeros(18), 1.0, False, False, {}),
            (np.zeros(18), 1.0, False, False, {}),
            (np.zeros(18), 1.0, True, False, {"winner": 1}),
        ]
        env.step.side_effect = step_returns
        env.get_reward_agent_two.return_value = 0.0
        env.get_info_agent_two.return_value = {}

        pool = MagicMock()
        pool.get_opponent.side_effect = [main_agent, opponent_agent]

        matchmaker = MagicMock()
        matchmaker.sample_opponent.return_value = (1, 2)

        orch = MagicMock()
        orch.get_opponent_pool.return_value = pool
        orch.get_matchmaker.return_value = matchmaker

        worker = LeagueWorker(env=env, orchestrator=orch, role=None, action_repeats=3)
        result = worker.run_episode(agent_id=1)

        # All 3 rewards accumulated into a single transition
        assert len(result["transitions"]) == 1
        assert result["transitions"][0].reward == pytest.approx(3.0)
        assert result["score_main"] == pytest.approx(3.0)


# ============================================================================
# RoleWrapper edge cases
# ============================================================================


class TestRoleWrapperEdgeCases:
    """Edge cases for RoleWrapper subclass behavior."""

    def test_update_stats_loss_increments_losses(self) -> None:
        """The 'else' branch of update_stats (loss) increments self.losses."""
        role = MainAgentRole(agent_id=1)
        role.update_stats("loss")
        assert role.losses == 1
        assert role.wins == 0
        assert role.draws == 0

    def test_main_agent_snapshot_counter_resets(self) -> None:
        """After should_snapshot returns True, _games_since_snapshot resets to 0."""
        role = MainAgentRole(agent_id=1, snapshot_interval=3)
        role.update_stats("win")
        role.update_stats("win")
        role.update_stats("win")

        assert role.should_snapshot() is True
        assert role._games_since_snapshot == 0

        # Needs another 3 games before next snapshot
        role.update_stats("win")
        assert role.should_snapshot() is False
        role.update_stats("win")
        assert role.should_snapshot() is False
        role.update_stats("win")
        assert role.should_snapshot() is True

    def test_win_rate_with_all_draws(self) -> None:
        """Win rate with all draws is 0.5."""
        role = MainAgentRole(agent_id=1)
        for _ in range(10):
            role.update_stats("draw")
        assert role.win_rate == pytest.approx(0.5)

    def test_win_rate_with_no_games(self) -> None:
        """Win rate with zero games is 0.0."""
        role = MainAgentRole(agent_id=1)
        assert role.win_rate == 0.0

    def test_main_exploiter_exactly_at_min_games(self) -> None:
        """MainExploiter at exactly min_games_before_reset checks win_rate."""
        role = MainExploiterRole(agent_id=1, reset_win_rate_threshold=0.5, min_games_before_reset=2)
        role.update_stats("win")
        role.update_stats("loss")
        # games_played=2 >= min_games=2, win_rate=0.5 >= threshold=0.5
        assert role.should_reset_to_main() is True

    def test_main_exploiter_one_below_min_games(self) -> None:
        """MainExploiter at min_games-1 returns False regardless of win_rate."""
        role = MainExploiterRole(agent_id=1, reset_win_rate_threshold=0.0, min_games_before_reset=2)
        role.update_stats("win")
        # games_played=1 < 2
        assert role.should_reset_to_main() is False

    def test_league_exploiter_role_enum(self) -> None:
        """LeagueExploiterRole has correct role enum."""
        role = LeagueExploiterRole(agent_id=5)
        assert role.role == AgentRole.LEAGUE_EXPLOITER
        assert role.agent_id == 5


# ============================================================================
# AbstractMatchmaker.set_main_agent_id side-effect
# ============================================================================


class TestAbstractMatchmakerSetMainAgentId:
    """set_main_agent_id updates both the matchmaker's ID and the payoff matrix."""

    def test_set_main_agent_id_updates_payoff_matrix(self) -> None:
        pm = PayOffMatrix(opponent_pool_size=5)
        elo = EloScorer()

        for aid in [1, 2]:
            pm.add_agent(aid)
            elo.add_agent(aid)

        pm.set_main_agent(1)

        matchmaker = ClassicMatchmaker(main_agent_id=1, scorer=elo, payoff_matrix=pm)
        assert matchmaker.get_main_agent_id() == 1

        matchmaker.set_main_agent_id(2)
        assert matchmaker.get_main_agent_id() == 2
        assert pm.main_agent_matrix_idx == pm.agent_id_to_matrix_idx[2]

    def test_set_main_agent_id_unregistered_raises(self) -> None:
        """Setting main agent to unregistered ID raises in payoff matrix."""
        pm = PayOffMatrix(opponent_pool_size=5)
        elo = EloScorer()
        pm.add_agent(1)
        elo.add_agent(1)
        pm.set_main_agent(1)

        matchmaker = ClassicMatchmaker(main_agent_id=1, scorer=elo, payoff_matrix=pm)
        with pytest.raises(ValueError, match="not registered"):
            matchmaker.set_main_agent_id(999)
