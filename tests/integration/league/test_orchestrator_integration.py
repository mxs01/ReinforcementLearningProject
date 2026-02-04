"""
Integration tests for Orchestrator: tests how OpponentPool, Matchmaker, and Snapshot work together.
"""

from typing import Callable

from agents.SAC import SACAgent
from league.opponent_pool import OpponentPool
from league.matchmaking import PayOffMatrix, EloScorer, ClassicMatchmaker
from league.orchestrator.base import Orchestrator


class TestOrchestratorPoolMatchmakerIntegration:
    """Tests for Orchestrator coordinating OpponentPool and Matchmaker."""

    def test_add_agent_registers_in_all_systems(self, orchestrator: Orchestrator, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Adding an agent to the pool should make it available for matchmaking."""
        agent = create_sac_agent()

        # Add agent to pool
        new_id, _ = orchestrator.get_opponent_pool().add_agent(agent)

        # Register in matchmaker systems
        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(new_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(new_id)

        # Verify agent is retrievable
        retrieved = orchestrator.get_opponent_pool().get_opponent(new_id)
        assert retrieved is agent

        # Verify it's in matchmaking
        assert new_id in orchestrator.get_matchmaker(
        ).get_payoff_matrix().agent_id_to_matrix_idx
        assert orchestrator.get_matchmaker().get_elo_scorer().get_elo_score(new_id) is not None

    def test_game_result_updates_both_payoff_and_elo(self, orchestrator: Orchestrator, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Processing a game result should update both PayoffMatrix and EloScorer."""
        main_agent = create_sac_agent()
        opponent = create_sac_agent()

        # Setup: add both agents
        main_id, _ = orchestrator.get_opponent_pool().add_agent(main_agent)
        opp_id, _ = orchestrator.get_opponent_pool().add_agent(opponent)

        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(main_id)
        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(opp_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(main_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(opp_id)

        # Get initial values
        initial_elo_main = orchestrator.get_matchmaker(
        ).get_elo_scorer().get_elo_score(main_id)
        initial_elo_opp = orchestrator.get_matchmaker(
        ).get_elo_scorer().get_elo_score(opp_id)

        # Process a win for main agent
        orchestrator._process_game_result(
            main_agent_id=main_id,
            opponent_agent_id=opp_id,
            score_agent_a=10.0,
            score_agent_b=5.0,
        )

        # ELO should have changed
        new_elo_main = orchestrator.get_matchmaker().get_elo_scorer().get_elo_score(main_id)
        new_elo_opp = orchestrator.get_matchmaker().get_elo_scorer().get_elo_score(opp_id)

        assert new_elo_main > initial_elo_main
        assert new_elo_opp < initial_elo_opp

        # Payoff matrix should have the win recorded
        win_ratio = orchestrator.get_matchmaker(
        ).get_payoff_matrix().get_win_ratio(main_id, opp_id)
        assert win_ratio == 1.0  # 1 win, 0 losses

    def test_game_result_draw_updates_correctly(self, orchestrator: Orchestrator, create_sac_agent: Callable[[], SACAgent]) -> None:
        """A draw should update payoff matrix and keep ELO similar."""
        main_agent = create_sac_agent()
        opponent = create_sac_agent()

        main_id, _ = orchestrator.get_opponent_pool().add_agent(main_agent)
        opp_id, _ = orchestrator.get_opponent_pool().add_agent(opponent)

        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(main_id)
        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(opp_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(main_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(opp_id)

        initial_elo_main = orchestrator.get_matchmaker(
        ).get_elo_scorer().get_elo_score(main_id)

        # Process a draw
        orchestrator._process_game_result(
            main_agent_id=main_id,
            opponent_agent_id=opp_id,
            score_agent_a=5.0,
            score_agent_b=5.0,
        )

        # ELO should stay approximately the same for equal-rated players
        new_elo_main = orchestrator.get_matchmaker().get_elo_scorer().get_elo_score(main_id)
        assert abs(new_elo_main - initial_elo_main) < 1.0

        # Payoff matrix should have 0.5 win ratio (draw)
        win_ratio = orchestrator.get_matchmaker(
        ).get_payoff_matrix().get_win_ratio(main_id, opp_id)
        assert win_ratio == 0.5

    def test_self_play_game_result_is_ignored(self, orchestrator: Orchestrator, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Playing against yourself should not update matchmaking."""
        agent = create_sac_agent()
        agent_id, _ = orchestrator.get_opponent_pool().add_agent(agent)

        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(agent_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(agent_id)

        initial_elo = orchestrator.get_matchmaker().get_elo_scorer().get_elo_score(agent_id)

        # Self-play
        orchestrator._process_game_result(
            main_agent_id=agent_id,
            opponent_agent_id=agent_id,
            score_agent_a=10.0,
            score_agent_b=5.0,
        )

        # ELO should be unchanged
        assert orchestrator.get_matchmaker().get_elo_scorer(
        ).get_elo_score(agent_id) == initial_elo


class TestOrchestratorSnapshotIntegration:
    """Tests for Orchestrator snapshot functionality."""

    def test_snapshot_creates_copy_in_pool(self, orchestrator: Orchestrator, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Snapshotting should add a deep copy to the pool."""
        original_agent = create_sac_agent()
        original_id, _ = orchestrator.get_opponent_pool().add_agent(original_agent)

        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(original_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(original_id)

        initial_pool_size = len(orchestrator.get_opponent_pool().agents)

        # Take snapshot
        orchestrator.snapshot(original_id)

        # Pool should have one more agent
        assert len(orchestrator.get_opponent_pool(
        ).agents) == initial_pool_size + 1

    def test_snapshot_inherits_elo(self, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Snapshot agent should inherit the ELO of the original."""
        # Create isolated orchestrator to avoid fixture conflicts
        pool = OpponentPool(max_pool_size=10)
        payoff = PayOffMatrix(opponent_pool_size=10)
        elo = EloScorer(initial_elo=1000.0)
        matchmaker = ClassicMatchmaker(
            main_agent_id=99, scorer=elo, payoff_matrix=payoff, epsilon_pfsp=0.8)
        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        original_agent = create_sac_agent()
        original_id, _ = pool.add_agent(original_agent)

        payoff.add_agent(original_id)
        elo.add_agent(original_id, current_elo=1500.0)

        initial_pool_ids = set(pool.get_agent_ids())

        # Take snapshot
        orch.snapshot(original_id)

        # Find the new agent id (the one not in initial set)
        current_pool_ids = set(pool.get_agent_ids())
        new_ids = current_pool_ids - initial_pool_ids
        assert len(new_ids) == 1
        new_id = new_ids.pop()

        # Snapshot should have same ELO
        snapshot_elo = elo.get_elo_score(new_id)
        assert snapshot_elo == 1500.0

    def test_snapshot_is_registered_in_payoff_matrix(self, orchestrator: Orchestrator, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Snapshot should be added to payoff matrix for sampling."""
        original_agent = create_sac_agent()
        original_id, _ = orchestrator.get_opponent_pool().add_agent(original_agent)

        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(original_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(original_id)

        # Take snapshot
        orchestrator.snapshot(original_id)

        # Find the new agent id
        new_id = orchestrator.get_opponent_pool().get_agent_ids()[-1]

        # Should be in payoff matrix
        assert new_id in orchestrator.get_matchmaker(
        ).get_payoff_matrix().agent_id_to_matrix_idx

    def test_snapshot_with_pool_overflow_triggers_prune(self, create_sac_agent: Callable[[], SACAgent]) -> None:
        """Snapshotting when pool is full should prune and still work."""
        # Small pool for testing
        pool = OpponentPool(max_pool_size=3)
        payoff = PayOffMatrix(opponent_pool_size=3)
        elo = EloScorer()
        matchmaker = ClassicMatchmaker(
            main_agent_id=0, scorer=elo, payoff_matrix=payoff, epsilon_pfsp=0.8)
        orch = Orchestrator(opponent_pool=pool, matchmaker=matchmaker)

        # Fill pool to capacity
        agent_ids = []
        for i in range(3):
            agent = create_sac_agent()
            aid, _ = pool.add_agent(agent)
            agent_ids.append(aid)
            payoff.add_agent(aid)
            elo.add_agent(aid)

        # Snapshot should still work (triggers prune internally)
        orch.snapshot(agent_ids[0])

        # Pool should still be at max
        assert len(pool.agents) == 3


class TestMatchmakingSamplingIntegration:
    """Tests for opponent sampling with populated pool."""

    def test_pfsp_sampling_with_multiple_agents(self, orchestrator: Orchestrator, create_sac_agent: Callable[[], SACAgent]) -> None:
        """PFSP should sample from available opponents based on win rates."""
        # Add main agent
        main_agent = create_sac_agent()
        main_id, _ = orchestrator.get_opponent_pool().add_agent(main_agent)
        orchestrator.get_matchmaker().get_payoff_matrix().add_agent(main_id)
        orchestrator.get_matchmaker().get_elo_scorer().add_agent(main_id)
        orchestrator.get_matchmaker().set_main_agent_id(main_id)

        # Add opponents
        opp_ids = []
        for _ in range(3):
            opp = create_sac_agent()
            oid, _ = orchestrator.get_opponent_pool().add_agent(opp)
            orchestrator.get_matchmaker().get_payoff_matrix().add_agent(oid)
            orchestrator.get_matchmaker().get_elo_scorer().add_agent(oid)
            opp_ids.append(oid)

        # Play some games to establish win rates
        for _ in range(5):
            orchestrator._process_game_result(
                main_id, opp_ids[0], 10, 5)  # Win vs opp 0
        for _ in range(5):
            orchestrator._process_game_result(
                main_id, opp_ids[1], 5, 10)  # Loss vs opp 1

        # Sample many times
        sampled = {oid: 0 for oid in opp_ids}
        for _ in range(100):
            _, opponent_id = orchestrator.get_matchmaker().sample_opponent()
            if opponent_id in sampled:
                sampled[opponent_id] += 1

        # Opponent with lower win rate (opp_ids[1]) should be sampled more often (PFSP)
        # But opp_ids[2] has 0 games, so win_ratio=0 -> very high sampling probability
        assert sampled[opp_ids[0]] < sampled[opp_ids[1]
                                             ] or sampled[opp_ids[2]] > 0
