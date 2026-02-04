import pytest

from league.matchmaking.elo_scorer import EloScorer


def test_add_agent_defaults_to_initial_elo() -> None:
    scorer = EloScorer(initial_elo=1200.0)
    scorer.add_agent(1)
    assert scorer.get_elo_score(1) == 1200.0


def test_add_agent_custom_elo() -> None:
    scorer = EloScorer()
    scorer.add_agent(1, current_elo=900.0)
    assert scorer.get_elo_score(1) == 900.0


def test_update_elo_changes_both_agents() -> None:
    scorer = EloScorer(initial_elo=1000.0, k_factor=32.0)
    scorer.add_agent(1)
    scorer.add_agent(2)
    pre_a = scorer.get_elo_score(1)
    pre_b = scorer.get_elo_score(2)

    scorer.update_elo(agent_id=1, opponent_id=2, result_score=1.0)

    post_a = scorer.get_elo_score(1)
    post_b = scorer.get_elo_score(2)
    assert post_a > pre_a
    assert post_b < pre_b


def test_update_elo_missing_agent_raises() -> None:
    scorer = EloScorer()
    scorer.add_agent(1)
    with pytest.raises(RuntimeError):
        scorer.update_elo(agent_id=1, opponent_id=2, result_score=1.0)


def test_get_most_similar_elo_id_requires_two_agents() -> None:
    scorer = EloScorer()
    scorer.add_agent(1)
    with pytest.raises(RuntimeError):
        scorer.get_most_similar_elo_id(1)


def test_remove_agent_deletes_rating() -> None:
    scorer = EloScorer()
    scorer.add_agent(1)
    scorer.remove_agent(1)
    with pytest.raises(RuntimeError):
        scorer.get_elo_score(1)


def test_get_max_elo_id() -> None:
    scorer = EloScorer(initial_elo=1000.0)
    scorer.add_agent(1, current_elo=1200.0)
    scorer.add_agent(2, current_elo=1100.0)
    scorer.add_agent(3, current_elo=1300.0)
    assert scorer.get_max_elo_id() == 3


def test_add_agent_duplicate_is_idempotent() -> None:
    scorer = EloScorer(initial_elo=1000.0)
    scorer.add_agent(1, current_elo=1200.0)
    # Adding again should not change the elo
    scorer.add_agent(1, current_elo=900.0)
    assert scorer.get_elo_score(1) == 1200.0


def test_update_elo_draw() -> None:
    scorer = EloScorer(initial_elo=1000.0, k_factor=32.0)
    scorer.add_agent(1)
    scorer.add_agent(2)
    pre_a = scorer.get_elo_score(1)
    pre_b = scorer.get_elo_score(2)

    scorer.update_elo(agent_id=1, opponent_id=2, result_score=0.5)

    # With equal elo and draw, scores should stay same
    assert scorer.get_elo_score(1) == pytest.approx(pre_a, abs=0.01)
    assert scorer.get_elo_score(2) == pytest.approx(pre_b, abs=0.01)


def test_compute_score_formula() -> None:
    scorer = EloScorer()
    # Same ELO => expected score is 0.5
    assert scorer.compute_score(1000, 1000) == pytest.approx(0.5)
    # Higher ELO => expected score > 0.5
    assert scorer.compute_score(1000, 1200) > 0.5
    # Lower ELO => expected score < 0.5
    assert scorer.compute_score(1200, 1000) < 0.5


def test_remove_nonexistent_agent_logs_warning() -> None:
    scorer = EloScorer()
    # Should not raise, just log a warning
    scorer.remove_agent(999)


def test_get_most_similar_elo_id_returns_closest() -> None:
    scorer = EloScorer()
    scorer.add_agent(1, current_elo=1000.0)
    scorer.add_agent(2, current_elo=1100.0)
    scorer.add_agent(3, current_elo=950.0)

    agent_id, opponent_id = scorer.get_most_similar_elo_id(1)
    assert agent_id == 1
    assert opponent_id == 3  # 950 is closer to 1000 than 1100
