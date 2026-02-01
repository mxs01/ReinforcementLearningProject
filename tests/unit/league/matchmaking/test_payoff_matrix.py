import pytest
from league.matchmaking.payoff_matrix import PayOffMatrix


@pytest.fixture(scope="function")
def payoff_matrix() -> PayOffMatrix:
    opponent_pool_size = 5
    return PayOffMatrix(opponent_pool_size=opponent_pool_size)


def test_assign_agent_id_new(payoff_matrix: PayOffMatrix) -> None:
    agent_id = 42
    matrix_idx = payoff_matrix.assign_agent_id(agent_id)
    assert matrix_idx in range(payoff_matrix.opponent_pool_size)
    assert payoff_matrix.agent_id_to_matrix_idx[agent_id] == matrix_idx
    assert payoff_matrix.matrix_idx_to_agent_id[matrix_idx] == agent_id


def test_assign_agent_id_existing(payoff_matrix: PayOffMatrix) -> None:
    agent_id = 42
    matrix_idx_1 = payoff_matrix.assign_agent_id(agent_id)
    matrix_idx_2 = payoff_matrix.assign_agent_id(agent_id)
    assert matrix_idx_1 == matrix_idx_2


def test_update_payoff_win(payoff_matrix: PayOffMatrix) -> None:
    agent_id_a = 1
    agent_id_b = 2
    matrix_idx_a = payoff_matrix.assign_agent_id(agent_id_a)
    matrix_idx_b = payoff_matrix.assign_agent_id(agent_id_b)
    payoff_matrix.update_payoff(agent_id_a, agent_id_b, result=1)
    assert payoff_matrix.counts[matrix_idx_a, matrix_idx_b, 0] == 1
    assert payoff_matrix.counts[matrix_idx_b, matrix_idx_a, 2] == 1


def test_update_payoff_loss(payoff_matrix: PayOffMatrix) -> None:
    agent_id_a = 1
    agent_id_b = 2
    matrix_idx_a = payoff_matrix.assign_agent_id(agent_id_a)
    matrix_idx_b = payoff_matrix.assign_agent_id(agent_id_b)
    payoff_matrix.update_payoff(agent_id_a, agent_id_b, result=-1)
    assert payoff_matrix.counts[matrix_idx_a, matrix_idx_b, 2] == 1
    assert payoff_matrix.counts[matrix_idx_b, matrix_idx_a, 0] == 1


def test_update_payoff_draw(payoff_matrix: PayOffMatrix) -> None:
    agent_id_a = 1
    agent_id_b = 2
    matrix_idx_a = payoff_matrix.assign_agent_id(agent_id_a)
    matrix_idx_b = payoff_matrix.assign_agent_id(agent_id_b)
    payoff_matrix.update_payoff(agent_id_a, agent_id_b, result=0)
    assert payoff_matrix.counts[matrix_idx_a, matrix_idx_b, 1] == 1
    assert payoff_matrix.counts[matrix_idx_b, matrix_idx_a, 1] == 1


def test_win_ratio(payoff_matrix: PayOffMatrix) -> None:
    agent_id_a = 1
    agent_id_b = 2
    matrix_idx_a = payoff_matrix.assign_agent_id(agent_id_a)
    matrix_idx_b = payoff_matrix.assign_agent_id(agent_id_b)
    # Agent A: 2 wins, 1 draw, 1 loss against Agent B
    payoff_matrix.update_payoff(agent_id_a, agent_id_b, result=1)
    payoff_matrix.update_payoff(agent_id_a, agent_id_b, result=1)
    payoff_matrix.update_payoff(agent_id_a, agent_id_b, result=0)
    payoff_matrix.update_payoff(agent_id_a, agent_id_b, result=-1)
    win_ratio = payoff_matrix.win_ratio[matrix_idx_a, matrix_idx_b]
    expected_win_ratio = (2 + 0.5 * 1) / 4
    assert abs(win_ratio - expected_win_ratio) < 1e-6


def test_win_ratio_no_games(payoff_matrix: PayOffMatrix) -> None:
    agent_id_a = 1
    agent_id_b = 2
    matrix_idx_a = payoff_matrix.assign_agent_id(agent_id_a)
    matrix_idx_b = payoff_matrix.assign_agent_id(agent_id_b)
    win_ratio = payoff_matrix.win_ratio[matrix_idx_a, matrix_idx_b]
    assert win_ratio == 0.0


def test_sample_pfsp_opponent(payoff_matrix: PayOffMatrix) -> None:
    # Assign multiple agents
    agent_ids = [1, 2, 3, 4, 5]
    for agent_id in agent_ids:
        payoff_matrix.assign_agent_id(agent_id)
    main_agent_id = 1

    # _sample_pfsp_opponent returns matrix_idx, not agent_id
    sampled_matrix_idx = payoff_matrix._sample_pfsp_opponent()
    sampled_agent_id = payoff_matrix.matrix_idx_to_agent_id[sampled_matrix_idx]

    assert sampled_agent_id in agent_ids
    assert sampled_agent_id != main_agent_id


def test_sample_weak_opponent(payoff_matrix: PayOffMatrix) -> None:
    # Assign multiple agents
    agent_ids = [1, 2, 3, 4, 5]
    for agent_id in agent_ids:
        payoff_matrix.assign_agent_id(agent_id)
    main_agent_id = 1

    # _sample_weak_opponent returns matrix_idx, not agent_id
    sampled_matrix_idx = payoff_matrix._sample_weak_opponent()
    sampled_agent_id = payoff_matrix.matrix_idx_to_agent_id[sampled_matrix_idx]

    assert sampled_agent_id in agent_ids
    assert sampled_agent_id != main_agent_id


def test_add_agent(payoff_matrix: PayOffMatrix) -> None:
    agent_id = 42
    payoff_matrix.add_agent(agent_id)
    assert agent_id in payoff_matrix.agent_id_to_matrix_idx
    assert payoff_matrix.matrix_idx_to_agent_id[payoff_matrix.agent_id_to_matrix_idx[agent_id]] == agent_id


def test_remove_agent(payoff_matrix: PayOffMatrix) -> None:
    agent_id = 42
    payoff_matrix.add_agent(agent_id)
    payoff_matrix.remove_agent(agent_id)
    assert agent_id not in payoff_matrix.agent_id_to_matrix_idx
    assert agent_id not in payoff_matrix.matrix_idx_to_agent_id.values()


def test_overflow_agent_assignment(payoff_matrix: PayOffMatrix) -> None:
    # Fill the payoff matrix to its capacity
    for i in range(payoff_matrix.opponent_pool_size):
        payoff_matrix.assign_agent_id(i)
    # Now try to add one more agent, which should raise an error
    with pytest.raises(ValueError):
        payoff_matrix.assign_agent_id(payoff_matrix.opponent_pool_size + 1)
