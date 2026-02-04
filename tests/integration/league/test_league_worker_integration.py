"""
Integration tests for LeagueWorker: tests episode execution with real Orchestrator.
"""

from typing import Callable
from unittest.mock import MagicMock

import numpy as np
from pytest_mock import MockerFixture

from agents.SAC import SACAgent
from league.orchestrator.league_worker import LeagueWorker, TransitionState
from league.orchestrator.base import Orchestrator
from league.orchestrator.role_wrapper import MainAgentRole, MainExploiterRole, LeagueExploiterRole
from league.opponent_pool import OpponentPool
from league.matchmaking import PayOffMatrix, EloScorer, ClassicMatchmaker


class TestLeagueWorkerWithOrchestrator:
    """Integration tests for LeagueWorker with real Orchestrator (mocked env)."""

    def test_run_episode_collects_transitions(self, mock_hockey_env: MagicMock, orchestrator: Orchestrator, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Running an episode should collect transitions and update matchmaking."""
        # Setup agents
        main_agent = create_sac_agent()
        opponent = create_sac_agent()

        main_id, _ = orchestrator.get_opponent_pool().add_agent(main_agent)
        opp_id, _ = orchestrator.get_opponent_pool().add_agent(opponent)

        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(main_id)
        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(opp_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(main_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(opp_id)
        orchestrator.get_matchmaker().set_main_agent_id(main_id)

        worker = LeagueWorker(
            env=mock_hockey_env,
            orchestrator=orchestrator,
            role=MainAgentRole(agent_id=main_id, snapshot_interval=10000),
        )

        result = worker.run_episode(agent_id=main_id)

        # Verify transitions collected
        assert len(result["transitions"]) == 2
        assert all(isinstance(t, TransitionState) for t in result["transitions"])

        # Verify scores
        assert result["score_main"] == 2.0  # 1.0 + 1.0
        assert result["main_id"] == main_id

    def test_run_episode_updates_role_stats(self, mock_hockey_env: MagicMock, orchestrator: Orchestrator, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Running an episode should update the role's game statistics."""
        main_agent = create_sac_agent()
        opponent = create_sac_agent()

        main_id, _ = orchestrator.get_opponent_pool().add_agent(main_agent)
        opp_id, _ = orchestrator.get_opponent_pool().add_agent(opponent)

        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(main_id)
        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(opp_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(main_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(opp_id)
        orchestrator.get_matchmaker().set_main_agent_id(main_id)

        role = MainAgentRole(agent_id=main_id, snapshot_interval=10000)
        worker = LeagueWorker(env=mock_hockey_env, orchestrator=orchestrator, role=role)

        assert role.games_played == 0

        worker.run_episode(agent_id=main_id)

        assert role.games_played == 1
        assert role.wins == 1  # Main agent won (score 2.0 vs 0.0)

    def test_run_episode_processes_game_result(self, mock_hockey_env: MagicMock, orchestrator: Orchestrator, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Running an episode should update ELO and payoff matrix."""
        main_agent = create_sac_agent()
        opponent = create_sac_agent()

        main_id, _ = orchestrator.get_opponent_pool().add_agent(main_agent)
        opp_id, _ = orchestrator.get_opponent_pool().add_agent(opponent)

        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(main_id)
        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(opp_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(main_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(opp_id)
        orchestrator.get_matchmaker().set_main_agent_id(main_id)

        initial_elo = orchestrator.get_matchmaker().get_elo_scorer().get_elo_score(main_id)

        worker = LeagueWorker(
            env=mock_hockey_env,
            orchestrator=orchestrator,
            role=MainAgentRole(agent_id=main_id, snapshot_interval=10000),
        )

        worker.run_episode(agent_id=main_id)

        # ELO should have increased (main agent won)
        new_elo = orchestrator.get_matchmaker().get_elo_scorer().get_elo_score(main_id)
        assert new_elo > initial_elo

    def test_snapshot_triggered_at_interval(self, mock_hockey_env: MagicMock, orchestrator: Orchestrator, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Snapshot should be triggered when interval is reached."""
        main_agent = create_sac_agent()
        opponent = create_sac_agent()

        main_id, _ = orchestrator.get_opponent_pool().add_agent(main_agent)
        opp_id, _ = orchestrator.get_opponent_pool().add_agent(opponent)

        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(main_id)
        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(opp_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(main_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(opp_id)
        orchestrator.get_matchmaker().set_main_agent_id(main_id)

        # Set snapshot interval to 1 for testing
        role = MainAgentRole(agent_id=main_id, snapshot_interval=1)
        # Manually set games_since_snapshot to trigger on next check
        role._games_since_snapshot = 1

        worker = LeagueWorker(env=mock_hockey_env, orchestrator=orchestrator, role=role)

        initial_pool_size = len(orchestrator.get_opponent_pool().agents)

        result = worker.run_episode(agent_id=main_id)

        # Snapshot should have been taken
        assert result["snapshot_taken"] is True
        assert len(orchestrator.get_opponent_pool().agents) == initial_pool_size + 1


class TestLeagueWorkerRoleIntegration:
    """Integration tests for different role types."""

    def test_main_exploiter_always_plays_main_agent(self, mock_hockey_env: MagicMock, create_sac_agent: Callable[[], SACAgent]) -> None:
        """MainExploiter should always play against the main agent."""
        pool = OpponentPool(max_pool_size=5)
        payoff = PayOffMatrix(opponent_pool_size=5)
        elo = EloScorer()
        matchmaker = ClassicMatchmaker(main_agent_id=0, scorer=elo, payoff_matrix=payoff, epsilon_pfsp=0.8)
        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        # Add main agent and other agents
        main_agent = create_sac_agent()
        main_id, _ = pool.add_agent(main_agent)
        payoff.add_agent(main_id)
        elo.add_agent(main_id)
        matchmaker.set_main_agent_id(main_id)

        for _ in range(3):
            opp = create_sac_agent()
            oid, _ = pool.add_agent(opp)
            payoff.add_agent(oid)
            elo.add_agent(oid)

        exploiter = create_sac_agent()
        exploiter_id, _ = pool.add_agent(exploiter)
        payoff.add_agent(exploiter_id)
        elo.add_agent(exploiter_id)

        role = MainExploiterRole(agent_id=exploiter_id)
        worker = LeagueWorker(env=mock_hockey_env, orchestrator=orch, role=role)

        result = worker.run_episode(agent_id=exploiter_id)

        # MainExploiter should have played against main_id
        assert result["opponent_id"] == main_id

    def test_exploiter_reset_detection(self, mock_hockey_env_long: MagicMock, create_sac_agent: Callable[[], SACAgent], mocker: MockerFixture) -> None:
        """MainExploiter should trigger reset when win rate exceeds threshold."""
        pool = OpponentPool(max_pool_size=5)
        payoff = PayOffMatrix(opponent_pool_size=5)
        elo = EloScorer()
        matchmaker = ClassicMatchmaker(main_agent_id=0, scorer=elo, payoff_matrix=payoff, epsilon_pfsp=0.8)
        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        main_agent = create_sac_agent()
        main_id, _ = pool.add_agent(main_agent)
        payoff.add_agent(main_id)
        elo.add_agent(main_id)
        matchmaker.set_main_agent_id(main_id)

        exploiter = create_sac_agent()
        exploiter_id, _ = pool.add_agent(exploiter)
        payoff.add_agent(exploiter_id)
        elo.add_agent(exploiter_id)

        # Low threshold and min_games for testing
        role = MainExploiterRole(
            agent_id=exploiter_id,
            reset_win_rate_threshold=0.5,
            min_games_before_reset=2,
        )
        worker = LeagueWorker(env=mock_hockey_env_long, orchestrator=orch, role=role)

        # Simulate winning games
        role.update_stats("win")
        role.update_stats("win")

        # Should trigger reset check
        assert worker.check_exploiter_reset() is True

        worker.reset_exploiter_stats()
        assert role.games_played == 0

    def test_league_exploiter_uses_pfsp(self, mock_hockey_env: MagicMock, create_sac_agent: Callable[[], SACAgent]) -> None:
        """LeagueExploiter should use PFSP to sample opponents."""
        pool = OpponentPool(max_pool_size=5)
        payoff = PayOffMatrix(opponent_pool_size=5)
        elo = EloScorer()
        matchmaker = ClassicMatchmaker(main_agent_id=0, scorer=elo, payoff_matrix=payoff, epsilon_pfsp=0.8)
        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        main_agent = create_sac_agent()
        main_id, _ = pool.add_agent(main_agent)
        payoff.add_agent(main_id)
        elo.add_agent(main_id)
        matchmaker.set_main_agent_id(main_id)

        # Add multiple opponents
        opp_ids = []
        for _ in range(3):
            opp = create_sac_agent()
            oid, _ = pool.add_agent(opp)
            payoff.add_agent(oid)
            elo.add_agent(oid)
            opp_ids.append(oid)

        league_exploiter = create_sac_agent()
        le_id, _ = pool.add_agent(league_exploiter)
        payoff.add_agent(le_id)
        elo.add_agent(le_id)

        role = LeagueExploiterRole(agent_id=le_id)
        worker = LeagueWorker(env=mock_hockey_env, orchestrator=orch, role=role)

        result = worker.run_episode(agent_id=le_id)

        # LeagueExploiter should have gotten an opponent from the pool (any valid opponent)
        all_valid_opponents = [*opp_ids, main_id, le_id]
        assert result["opponent_id"] in all_valid_opponents


class TestMultiEpisodeIntegration:
    """Tests for running multiple episodes."""

    def test_multiple_episodes_update_elo_progressively(self, mocker: MockerFixture, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Running multiple episodes should progressively update ELO."""
        pool = OpponentPool(max_pool_size=5)
        payoff = PayOffMatrix(opponent_pool_size=5)
        elo = EloScorer()
        matchmaker = ClassicMatchmaker(main_agent_id=0, scorer=elo, payoff_matrix=payoff, epsilon_pfsp=0.8)
        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        main_agent = create_sac_agent()
        main_id, _ = pool.add_agent(main_agent)
        payoff.add_agent(main_id)
        elo.add_agent(main_id)
        matchmaker.set_main_agent_id(main_id)

        opponent = create_sac_agent()
        opp_id, _ = pool.add_agent(opponent)
        payoff.add_agent(opp_id)
        elo.add_agent(opp_id)

        elo_history = [elo.get_elo_score(main_id)]

        for i in range(5):
            mock_env = mocker.MagicMock()
            mock_env.reset.return_value = (np.zeros((18,)), {})
            mock_env.obs_agent_two.return_value = np.zeros((18,))
            mock_env.get_reward_agent_two.return_value = 0.0
            mock_env.get_info_agent_two.return_value = None
            mock_env.step.side_effect = [
                (np.zeros((18,)), 1.0, False, False, {}),
                (np.zeros((18,)), 1.0, True, False, {"winner": 1}),
            ]

            worker = LeagueWorker(
                env=mock_env,
                orchestrator=orch,
                role=MainAgentRole(agent_id=main_id, snapshot_interval=10000),
            )
            worker.run_episode(agent_id=main_id)
            elo_history.append(elo.get_elo_score(main_id))

        # ELO should have increased over time (all wins)
        assert elo_history[-1] > elo_history[0]
        # Each win should increase ELO
        for i in range(1, len(elo_history)):
            assert elo_history[i] > elo_history[i - 1]

    def test_payoff_matrix_accumulates_game_counts(self, mocker: MockerFixture, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Multiple games should accumulate in payoff matrix."""
        pool = OpponentPool(max_pool_size=5)
        payoff = PayOffMatrix(opponent_pool_size=5)
        elo = EloScorer()
        matchmaker = ClassicMatchmaker(main_agent_id=0, scorer=elo, payoff_matrix=payoff, epsilon_pfsp=0.8)
        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        main_agent = create_sac_agent()
        main_id, _ = pool.add_agent(main_agent)
        payoff.add_agent(main_id)
        elo.add_agent(main_id)
        matchmaker.set_main_agent_id(main_id)

        opponent = create_sac_agent()
        opp_id, _ = pool.add_agent(opponent)
        payoff.add_agent(opp_id)
        elo.add_agent(opp_id)

        for i in range(10):
            mock_env = mocker.MagicMock()
            mock_env.reset.return_value = (np.zeros((18,)), {})
            mock_env.obs_agent_two.return_value = np.zeros((18,))
            mock_env.get_reward_agent_two.return_value = 0.0
            mock_env.get_info_agent_two.return_value = None
            mock_env.step.side_effect = [
                (np.zeros((18,)), 1.0, False, False, {}),
                (np.zeros((18,)), 1.0, True, False, {}),
            ]

            worker = LeagueWorker(
                env=mock_env,
                orchestrator=orch,
                role=MainAgentRole(agent_id=main_id, snapshot_interval=10000),
            )
            worker.run_episode(agent_id=main_id)

        # Should have 10 games recorded
        idx_main = payoff.agent_id_to_matrix_idx[main_id]
        idx_opp = payoff.agent_id_to_matrix_idx[opp_id]
        total_games = (
            payoff.counts[idx_main, idx_opp, 0]  # wins
            + payoff.counts[idx_main, idx_opp, 1]  # draws
            + payoff.counts[idx_main, idx_opp, 2]  # losses
        )
        assert total_games == 10
