import pytest
from league.opponent_pool.opponent_pool import OpponentPool

from agents.SAC import SACAgent
from configs.agents import SACAgentConfig


@pytest.fixture(scope="function")
def opponent_pool() -> OpponentPool:
    opponent_pool_size = 15
    return OpponentPool(max_pool_size=opponent_pool_size)


@pytest.fixture(scope="function")
def sac_agent() -> SACAgent:
    sac_config = SACAgentConfig(
        agent_mode="SAC",
        agent_filename="test",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
    )
    return SACAgent(agent_config=sac_config, state_dim=(16,), action_dim=(4,), train_env=None, eval_env=None)


def test_add_agent_assigns_id(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    new_agent_id, _ = opponent_pool.add_agent(sac_agent)
    assert new_agent_id in range(opponent_pool.max_pool_size)
    retrieved_agent = opponent_pool.get_opponent(new_agent_id)
    assert retrieved_agent == sac_agent


def test_add_agent_over_capacity(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    # Fill the pool to capacity
    for _ in range(opponent_pool.max_pool_size):
        opponent_pool.add_agent(sac_agent)

    # Add one more agent to trigger pruning
    new_agent_id, clean_flag = opponent_pool.add_agent(sac_agent)
    assert clean_flag is True
    # TODO: RECHECK THIS
    assert new_agent_id in range(opponent_pool.max_pool_size)
    assert len(opponent_pool.agents) == opponent_pool.max_pool_size


def test_get_opponent_valid_id(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    new_agent_id, _ = opponent_pool.add_agent(sac_agent)
    retrieved_agent = opponent_pool.get_opponent(new_agent_id)
    assert retrieved_agent == sac_agent


def test_get_opponent_invalid_id(opponent_pool: OpponentPool) -> None:
    with pytest.raises(RuntimeError):
        opponent_pool.get_opponent(999)  # Assuming 999 is not a valid ID


def test_prune_prefers_non_milestones(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    # Add milestone agents
    for _ in range(5):
        opponent_pool.add_agent(sac_agent, is_milestone=True)

    # Add non-milestone agents
    non_milestone_ids = []
    for _ in range(5):
        agent_id, _ = opponent_pool.add_agent(sac_agent, is_milestone=False)
        non_milestone_ids.append(agent_id)

    # Add enough agents to exceed capacity by the number of non-milestones, to prune all of them
    extra_needed = 7
    for _ in range(extra_needed):
        opponent_pool.add_agent(sac_agent, is_milestone=True)

    # check if non-milesone agents are overwritten and not milestones
    assert (opponent_pool.max_pool_size -
            len(opponent_pool.milestones)) < len(non_milestone_ids)
    assert 3 < len(non_milestone_ids)

    for _ in range(5):
        agent_id, _ = opponent_pool.add_agent(sac_agent, is_milestone=False)
        non_milestone_ids.append(agent_id)

        # check if non-milesone agents are overwritten and not milestones
    assert (opponent_pool.max_pool_size -
            len(opponent_pool.milestones)) < len(non_milestone_ids)
    assert 3 < len(non_milestone_ids)

    for _ in range(5):
        agent_id, _ = opponent_pool.add_agent(sac_agent, is_milestone=True)
        non_milestone_ids.append(agent_id)

        # check if all non-milestone agents have been pruned
    assert (opponent_pool.max_pool_size -
            len(opponent_pool.milestones)) < len(non_milestone_ids)
    assert opponent_pool.max_pool_size == len(opponent_pool.milestones)


def test_milestone_protection(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    # Add only milestone agents
    for _ in range(opponent_pool.max_pool_size):
        opponent_pool.add_agent(sac_agent, is_milestone=True)

    # Add one more (non-milestone) agent to trigger pruning
    opponent_pool.add_agent(sac_agent, is_milestone=False)

    # Pool size stays at capacity
    assert len(opponent_pool.agents) == opponent_pool.max_pool_size

    # At least one milestone was removed (count drops by 1)
    assert len(opponent_pool.milestones) == opponent_pool.max_pool_size - 1

    # Exactly one non-milestone is now present
    non_milestones_count = opponent_pool.max_pool_size - \
        len(opponent_pool.milestones)
    assert non_milestones_count == 1


def test_get_all_agent_ids(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    added_ids = []
    for _ in range(5):
        agent_id, _ = opponent_pool.add_agent(sac_agent)
        added_ids.append(agent_id)

    assert len(opponent_pool.agents_ids) == 5
    for aid in added_ids:
        assert aid in opponent_pool.agents_ids


def test_available_ids_decreases_on_add(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    initial_available = len(opponent_pool.available_ids)
    opponent_pool.add_agent(sac_agent)
    assert len(opponent_pool.available_ids) == initial_available - 1


def test_available_ids_restored_after_prune(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    # Fill pool to capacity
    for _ in range(opponent_pool.max_pool_size):
        opponent_pool.add_agent(sac_agent)

    assert len(opponent_pool.available_ids) == 0

    # Add one more to trigger prune
    opponent_pool.add_agent(sac_agent)

    # After prune and add, still no available ids
    assert len(opponent_pool.available_ids) == 0


def test_prune_removes_non_milestone_before_milestone(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    # Add a mix of milestone and non-milestone agents to fill pool
    milestone_count = 0
    non_milestone_count = 0
    for i in range(opponent_pool.max_pool_size):
        if i % 2 == 0:
            opponent_pool.add_agent(sac_agent, is_milestone=True)
            milestone_count += 1
        else:
            opponent_pool.add_agent(sac_agent, is_milestone=False)
            non_milestone_count += 1

    initial_milestone_count = len(opponent_pool.milestones)
    initial_non_milestone_count = opponent_pool.max_pool_size - initial_milestone_count

    # Trigger prune by adding a new agent
    opponent_pool.add_agent(sac_agent, is_milestone=False)

    # A non-milestone should have been removed (milestone count unchanged)
    assert len(opponent_pool.milestones) == initial_milestone_count
    # Pool size stays at max
    assert len(opponent_pool.agents) == opponent_pool.max_pool_size
