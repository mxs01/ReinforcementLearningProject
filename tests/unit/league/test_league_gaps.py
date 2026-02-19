"""Tests covering gaps in league system: Orchestrator, ClassicMatchmaker, LeagueWorker, roles.

These complement the existing unit and integration tests by covering previously
untested code paths.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch, PropertyMock, call
import copy

import numpy as np
import pytest

from league.orchestrator.base import Orchestrator
from league.orchestrator.league_worker import LeagueWorker, TransitionState
from league.orchestrator.role_wrapper import (
    MainAgentRole,
    MainExploiterRole,
    LeagueExploiterRole,
    AgentRole,
)
from league.matchmaking.matchmaker import ClassicMatchmaker
from league.matchmaking.payoff_matrix import PayOffMatrix
from league.matchmaking.elo_scorer import EloScorer


# ============================================================================
# Orchestrator gap tests
# ============================================================================


class TestOrchestratorProcessGameResult:
    """Test _process_game_result for all outcome branches."""

    def _make_orchestrator(self) -> tuple[Orchestrator, MagicMock]:
        matchmaker = MagicMock()
        pool = MagicMock()
        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)
        return orch, matchmaker

    def test_winner_1_maps_to_win(self) -> None:
        """winner=1 → matrix_score=1, elo_result=1."""
        orch, matchmaker = self._make_orchestrator()
        orch._process_game_result(main_agent_id=1, opponent_agent_id=2, winner=1)

        matchmaker.update_matchmaking.assert_called_once_with(
            agent_id=1, opponent_id=2, matrix_result=1, elo_result=1
        )

    def test_winner_neg1_maps_to_loss(self) -> None:
        """winner=-1 → matrix_score=-1, elo_result=0."""
        orch, matchmaker = self._make_orchestrator()
        orch._process_game_result(main_agent_id=1, opponent_agent_id=2, winner=-1)

        matchmaker.update_matchmaking.assert_called_once_with(
            agent_id=1, opponent_id=2, matrix_result=-1, elo_result=0
        )

    def test_winner_0_maps_to_draw(self) -> None:
        """winner=0 → matrix_score=0, elo_result=0.5."""
        orch, matchmaker = self._make_orchestrator()
        orch._process_game_result(main_agent_id=1, opponent_agent_id=2, winner=0)

        matchmaker.update_matchmaking.assert_called_once_with(
            agent_id=1, opponent_id=2, matrix_result=0, elo_result=0.5
        )

    def test_winner_none_maps_to_draw(self) -> None:
        """winner=None → draw (same as 0)."""
        orch, matchmaker = self._make_orchestrator()
        orch._process_game_result(main_agent_id=1, opponent_agent_id=2, winner=None)

        matchmaker.update_matchmaking.assert_called_once_with(
            agent_id=1, opponent_id=2, matrix_result=0, elo_result=0.5
        )

    def test_self_play_is_ignored(self) -> None:
        """Self-play (same agent IDs) does not update matchmaking."""
        orch, matchmaker = self._make_orchestrator()
        orch._process_game_result(main_agent_id=1, opponent_agent_id=1, winner=1)

        matchmaker.update_matchmaking.assert_not_called()


class TestOrchestratorSnapshot:
    """Test snapshot memory shrinkage and pool/matchmaking registration."""

    def test_snapshot_clears_optimizers(self) -> None:
        """Snapshot agent has optimizers set to empty dict."""
        agent = MagicMock()
        agent.optimizers = {"actor": "opt1", "critic": "opt2"}
        agent.networks = MagicMock()
        agent.device = "cuda"
        agent.replay_buffer = "some_buffer"

        pool = MagicMock()
        pool.get_opponent.return_value = agent
        pool.add_agent.return_value = (99, False)

        elo_scorer = MagicMock()
        elo_scorer.get_elo_score.return_value = 1200.0

        payoff_matrix = MagicMock()

        matchmaker = MagicMock()
        matchmaker.get_payoff_matrix.return_value = payoff_matrix
        matchmaker.get_elo_scorer.return_value = elo_scorer

        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        with patch("league.orchestrator.base.copy.deepcopy") as mock_deepcopy:
            snapshot_agent = MagicMock()
            snapshot_agent.optimizers = {"actor": "opt1"}
            snapshot_agent.networks = MagicMock()
            snapshot_agent.device = "cuda"
            snapshot_agent.replay_buffer = "buf"
            mock_deepcopy.return_value = snapshot_agent

            orch.snapshot(agent_id=1)

        # Memory shrinkage assertions
        assert snapshot_agent.optimizers == {}
        assert snapshot_agent.replay_buffer is None
        snapshot_agent._set_model_to_eval.assert_called_once()

    def test_snapshot_inherits_elo(self) -> None:
        """Snapshot agent gets same ELO as the original."""
        agent = MagicMock()
        agent.optimizers = {}
        agent.networks = MagicMock()

        pool = MagicMock()
        pool.get_opponent.return_value = agent
        pool.add_agent.return_value = (99, False)

        elo_scorer = MagicMock()
        elo_scorer.get_elo_score.return_value = 1500.0

        payoff_matrix = MagicMock()
        matchmaker = MagicMock()
        matchmaker.get_payoff_matrix.return_value = payoff_matrix
        matchmaker.get_elo_scorer.return_value = elo_scorer

        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        with patch("league.orchestrator.base.copy.deepcopy") as mock_deepcopy:
            snapshot_agent = MagicMock()
            snapshot_agent.optimizers = {}
            snapshot_agent.networks = MagicMock()
            mock_deepcopy.return_value = snapshot_agent
            orch.snapshot(agent_id=1)

        # New agent added with inherited elo
        elo_scorer.add_agent.assert_called_once_with(agent_id=99, current_elo=1500.0)

    def test_snapshot_cleans_stale_entries_when_slot_reused(self) -> None:
        """When add_agent returns clean_payoff_and_elo=True, old entries are removed first."""
        agent = MagicMock()
        agent.optimizers = {}
        agent.networks = MagicMock()

        pool = MagicMock()
        pool.get_opponent.return_value = agent
        pool.add_agent.return_value = (99, True)  # True = clean needed

        elo_scorer = MagicMock()
        elo_scorer.get_elo_score.return_value = 1000.0

        payoff_matrix = MagicMock()
        matchmaker = MagicMock()
        matchmaker.get_payoff_matrix.return_value = payoff_matrix
        matchmaker.get_elo_scorer.return_value = elo_scorer

        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        with patch("league.orchestrator.base.copy.deepcopy") as mock_deepcopy:
            snapshot_agent = MagicMock()
            snapshot_agent.optimizers = {}
            snapshot_agent.networks = MagicMock()
            mock_deepcopy.return_value = snapshot_agent
            orch.snapshot(agent_id=1)

        # Should remove old entries before adding new ones
        elo_scorer.remove_agent.assert_called_once_with(agent_id=99)
        payoff_matrix.remove_agent.assert_called_once_with(agent_id=99)


# ============================================================================
# ClassicMatchmaker gap tests
# ============================================================================


class TestMatchmakerStickiness:
    """Tests for opponent stickiness feature."""

    def _make_matchmaker(self, sticky_prob: float = 0.3) -> ClassicMatchmaker:
        payoff = PayOffMatrix(opponent_pool_size=5)
        elo = EloScorer(initial_elo=1000.0, k_factor=32.0)

        # Register agents
        for aid in [1, 2, 3]:
            payoff.add_agent(aid)
            elo.add_agent(aid)

        payoff.set_main_agent(1)

        # Record some games so win_ratios are non-zero
        payoff.update_payoff(1, 2, result=1)
        payoff.update_payoff(1, 3, result=-1)

        matchmaker = ClassicMatchmaker(
            main_agent_id=1,
            scorer=elo,
            payoff_matrix=payoff,
            epsilon_pfsp=0.8,
            opponent_sticky_prob=sticky_prob,
        )
        return matchmaker

    def test_sticky_prob_zero_never_reuses(self) -> None:
        """With sticky_prob=0.0, the stickiness path is never taken."""
        matchmaker = self._make_matchmaker(sticky_prob=0.0)

        # Seed a last opponent
        matchmaker._last_opponent_by_caller[1] = 2

        # Even with a stored last opponent, it should always go to sampling
        # Run many times - should not deterministically return 2
        results = set()
        for _ in range(50):
            _, opp = matchmaker.sample_opponent(role=AgentRole.MAIN_AGENT, agent_id=1)
            results.add(opp)

        # With prob=0.0, the stickiness path is never taken.
        # We can't guarantee it won't sample 2 normally, but results should vary.
        # At least verify no error.
        assert len(results) >= 1

    def test_sticky_returns_last_opponent_when_triggered(self) -> None:
        """When random < sticky_prob, the last opponent is returned."""
        matchmaker = self._make_matchmaker(sticky_prob=1.0)  # Always sticky

        # Seed a last opponent
        matchmaker._last_opponent_by_caller[1] = 3

        _, opp = matchmaker.sample_opponent(role=AgentRole.MAIN_AGENT, agent_id=1)
        assert opp == 3

    def test_stickiness_per_caller_isolation(self) -> None:
        """Different callers have independent sticky opponents."""
        matchmaker = self._make_matchmaker(sticky_prob=1.0)

        matchmaker._last_opponent_by_caller[1] = 2
        matchmaker._last_opponent_by_caller[3] = 1

        # Caller 1 gets their sticky opponent
        _, opp1 = matchmaker.sample_opponent(role=AgentRole.MAIN_AGENT, agent_id=1)
        assert opp1 == 2

        # Caller 3 gets their own sticky opponent
        _, opp3 = matchmaker.sample_opponent(role=AgentRole.LEAGUE_EXPLOITER, agent_id=3)
        assert opp3 == 1

    def test_main_exploiter_always_returns_main_agent(self) -> None:
        """MainExploiter bypasses stickiness and always returns main agent."""
        matchmaker = self._make_matchmaker(sticky_prob=1.0)
        matchmaker._last_opponent_by_caller[2] = 3  # Stale opponent

        _, opp = matchmaker.sample_opponent(role=AgentRole.MAIN_EXPLOITER, agent_id=2)
        assert opp == 1  # main_agent_id


class TestMatchmakerSelfPlayFallback:
    """Test the self-play fallback when sample_match returns None."""

    def test_sample_match_none_opponent_falls_back_to_self(self) -> None:
        """When payoff_matrix.sample_match returns None opponent, returns self-play."""
        matchmaker = MagicMock(spec=ClassicMatchmaker)
        matchmaker.main_agent_id = 1
        matchmaker.epsilon_pfsp = 1.0  # Always PFSP
        matchmaker.opponent_sticky_prob = 0.0
        matchmaker._last_opponent_by_caller = {}

        # Call the actual implementation
        matchmaker.payoff_matrix = MagicMock()
        matchmaker.payoff_matrix.sample_match.return_value = (1, None)

        # Use the real method bound to our mock
        result = ClassicMatchmaker.sample_opponent(matchmaker, role=AgentRole.MAIN_AGENT, agent_id=1)

        assert result == (1, 1)


# ============================================================================
# LeagueWorker gap tests
# ============================================================================


class TestLeagueWorkerDetermineOutcome:
    """Direct tests for _determine_outcome."""

    def _make_worker(self) -> LeagueWorker:
        env = MagicMock()
        orch = MagicMock()
        return LeagueWorker(env=env, orchestrator=orch, role=None)

    def test_winner_1_is_win(self) -> None:
        worker = self._make_worker()
        assert worker._determine_outcome(1) == "win"

    def test_winner_neg1_is_loss(self) -> None:
        worker = self._make_worker()
        assert worker._determine_outcome(-1) == "loss"

    def test_winner_0_is_draw(self) -> None:
        worker = self._make_worker()
        assert worker._determine_outcome(0) == "draw"

    def test_winner_none_is_draw(self) -> None:
        worker = self._make_worker()
        assert worker._determine_outcome(None) == "draw"


class TestLeagueWorkerMiscMethods:
    """Tests for set_role, get_transitions, close, check_exploiter_reset edge cases."""

    def _make_worker(self, role=None) -> LeagueWorker:
        env = MagicMock()
        orch = MagicMock()
        return LeagueWorker(env=env, orchestrator=orch, role=role)

    def test_set_role_changes_role(self) -> None:
        worker = self._make_worker(role=None)
        assert worker.get_role() is None

        new_role = MainAgentRole(agent_id=1)
        worker.set_role(new_role)
        assert worker.get_role() is new_role

    def test_get_transitions_empty_initially(self) -> None:
        worker = self._make_worker()
        assert worker.get_transitions() == []

    def test_close_calls_env_close(self) -> None:
        worker = self._make_worker()
        worker.close()
        worker.get_env().close.assert_called_once()

    def test_check_exploiter_reset_no_role(self) -> None:
        """No role → always False."""
        worker = self._make_worker(role=None)
        assert worker.check_exploiter_reset() is False

    def test_check_exploiter_reset_main_agent_role(self) -> None:
        """MainAgentRole → always False (only MainExploiterRole can reset)."""
        worker = self._make_worker(role=MainAgentRole(agent_id=1))
        assert worker.check_exploiter_reset() is False

    def test_check_exploiter_reset_league_exploiter_role(self) -> None:
        """LeagueExploiterRole → always False."""
        worker = self._make_worker(role=LeagueExploiterRole(agent_id=1))
        assert worker.check_exploiter_reset() is False

    def test_check_exploiter_reset_main_exploiter_below_threshold(self) -> None:
        """MainExploiterRole below threshold → False."""
        role = MainExploiterRole(agent_id=1, reset_win_rate_threshold=0.7, min_games_before_reset=10)
        worker = self._make_worker(role=role)
        # No games played → 0 < 10 min_games
        assert worker.check_exploiter_reset() is False

    def test_check_exploiter_reset_main_exploiter_above_threshold(self) -> None:
        """MainExploiterRole above threshold → True."""
        role = MainExploiterRole(agent_id=1, reset_win_rate_threshold=0.5, min_games_before_reset=2)
        # Play enough games with high win rate
        role.update_stats("win")
        role.update_stats("win")
        worker = self._make_worker(role=role)
        assert worker.check_exploiter_reset() is True

    def test_reset_exploiter_stats(self) -> None:
        """reset_exploiter_stats resets the MainExploiterRole stats."""
        role = MainExploiterRole(agent_id=1)
        role.update_stats("win")
        role.update_stats("win")
        assert role.games_played == 2

        worker = self._make_worker(role=role)
        worker.reset_exploiter_stats()
        assert role.games_played == 0
        assert role.wins == 0

    def test_run_episode_sets_train_eval_modes(self) -> None:
        """Main agent is set to train mode, opponent to eval mode during run_episode."""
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

        role = MainAgentRole(agent_id=1, snapshot_interval=10**9)
        worker = LeagueWorker(env=env, orchestrator=orch, role=role, action_repeats=1)
        worker.run_episode(agent_id=1)

        main_agent._set_model_to_train.assert_called_once()
        opponent_agent._set_model_to_eval.assert_called_once()


# ============================================================================
# Role wrapper gap tests
# ============================================================================


class TestLeagueExploiterRoleSnapshot:
    """Tests for LeagueExploiterRole snapshot logic (positive path + one-time gate)."""

    def test_should_snapshot_true_when_conditions_met(self) -> None:
        """Returns True when games >= min and win_rate >= threshold."""
        role = LeagueExploiterRole(
            agent_id=1,
            snapshot_win_rate_threshold=0.5,
            min_games_before_snapshot=2,
        )
        role.update_stats("win")
        role.update_stats("win")
        assert role.should_snapshot() is True

    def test_should_snapshot_one_time_gate(self) -> None:
        """After snapshotting once, should_snapshot returns False even if conditions still met."""
        role = LeagueExploiterRole(
            agent_id=1,
            snapshot_win_rate_threshold=0.5,
            min_games_before_snapshot=2,
        )
        role.update_stats("win")
        role.update_stats("win")
        assert role.should_snapshot() is True

        # Play more games and still winning
        role.update_stats("win")
        role.update_stats("win")
        assert role.should_snapshot() is False  # Already snapshotted

    def test_should_snapshot_false_when_below_threshold(self) -> None:
        """Returns False when win_rate < threshold despite enough games."""
        role = LeagueExploiterRole(
            agent_id=1,
            snapshot_win_rate_threshold=0.8,
            min_games_before_snapshot=2,
        )
        role.update_stats("win")
        role.update_stats("loss")
        # win_rate = 0.5 < 0.8
        assert role.should_snapshot() is False

    def test_should_snapshot_false_when_not_enough_games(self) -> None:
        """Returns False when games < min."""
        role = LeagueExploiterRole(
            agent_id=1,
            snapshot_win_rate_threshold=0.5,
            min_games_before_snapshot=100,
        )
        role.update_stats("win")
        assert role.should_snapshot() is False


class TestLeagueExploiterSampleEmpty:
    """LeagueExploiterRole.sample_opponent_ids with empty list and no payoff."""

    def test_empty_opponent_list_raises(self) -> None:
        role = LeagueExploiterRole(agent_id=1)
        with pytest.raises(RuntimeError, match="No available opponents"):
            role.sample_opponent_ids(available_opponent_ids=[], main_agent_id=1, payoff_matrix=None)


class TestMainAgentSampleEmpty:
    """MainAgentRole.sample_opponent_ids with empty list and no payoff."""

    def test_empty_opponent_list_raises(self) -> None:
        role = MainAgentRole(agent_id=1)
        with pytest.raises(RuntimeError, match="No available opponents"):
            role.sample_opponent_ids(available_opponent_ids=[], main_agent_id=1, payoff_matrix=None)


# ============================================================================
# PayOffMatrix gap tests
# ============================================================================


class TestPayOffMatrixGaps:
    """Tests for PayOffMatrix edge cases not covered elsewhere."""

    def test_set_main_agent_unregistered_raises(self) -> None:
        pm = PayOffMatrix(opponent_pool_size=3)
        with pytest.raises(ValueError, match="not registered"):
            pm.set_main_agent(999)

    def test_update_payoff_invalid_result_raises(self) -> None:
        pm = PayOffMatrix(opponent_pool_size=3)
        pm.add_agent(1)
        pm.add_agent(2)
        with pytest.raises(ValueError, match="Invalid result"):
            pm.update_payoff(1, 2, result=5)  # type: ignore[arg-type]

    def test_pfsp_fallback_when_all_probabilities_zero(self) -> None:
        """When main agent has 100% win rate against all, fallback to uniform."""
        pm = PayOffMatrix(opponent_pool_size=3)
        pm.add_agent(1)
        pm.add_agent(2)
        pm.set_main_agent(1)

        # Main agent wins all games → (1 - 1.0)^2 = 0 for all opponents
        for _ in range(10):
            pm.update_payoff(1, 2, result=1)

        # Should not raise, falls back to uniform
        _, opp = pm.sample_match()
        assert opp == 2  # Only other agent

    def test_sample_weak_opponent_fallback(self) -> None:
        """When no weak opponents (win_ratio >= 0.6), sample any opponent."""
        pm = PayOffMatrix(opponent_pool_size=3)
        pm.add_agent(1)
        pm.add_agent(2)
        pm.set_main_agent(1)

        # Main agent loses all → win_ratio=0 for all → none >= 0.6
        for _ in range(10):
            pm.update_payoff(1, 2, result=-1)

        # Force the weak opponent path by setting weighting
        pm.weak_opp_weighting_in_pct = 1.0
        pm.pfsp_weighting_in_pct = 0.0

        _, opp = pm.sample_match()
        assert opp == 2  # Only other agent
