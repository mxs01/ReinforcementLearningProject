import pytest
from league.opponent_pool.opponent_pool import OpponentPool

from agents.SAC import SACAgent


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
    # Pruning frees a slot, so the new id must still be within pool bounds.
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

    assert len(opponent_pool.get_agent_ids()) == 5
    for aid in added_ids:
        assert aid in opponent_pool.get_agent_ids()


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
    # Verify we have both milestone and non-milestone agents
    assert initial_milestone_count > 0

    # Trigger prune by adding a new agent
    opponent_pool.add_agent(sac_agent, is_milestone=False)

    # A non-milestone should have been removed (milestone count unchanged)
    assert len(opponent_pool.milestones) == initial_milestone_count
    # Pool size stays at max
    assert len(opponent_pool.agents) == opponent_pool.max_pool_size


# ============================================================================
# Tests for never_delete flag
# ============================================================================


def test_never_delete_agent_not_removed_on_prune(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    """Agents marked as never_delete should never be removed during pruning."""
    # Add a never_delete agent
    never_delete_id, _ = opponent_pool.add_agent(sac_agent, never_delete=True)

    # Fill remaining pool with regular agents
    for _ in range(opponent_pool.max_pool_size - 1):
        opponent_pool.add_agent(sac_agent)

    # Trigger multiple prunes
    for _ in range(5):
        opponent_pool.add_agent(sac_agent)

    # never_delete agent should still be in pool
    assert never_delete_id in opponent_pool.get_agent_ids()
    assert never_delete_id in opponent_pool.never_delete


def test_never_delete_protected_over_milestones(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    """never_delete agents should be protected even when all others are milestones."""
    # Add never_delete agent
    never_delete_id, _ = opponent_pool.add_agent(sac_agent, never_delete=True)

    # Fill pool with milestone agents
    milestone_ids = []
    for _ in range(opponent_pool.max_pool_size - 1):
        mid, _ = opponent_pool.add_agent(sac_agent, is_milestone=True)
        milestone_ids.append(mid)

    initial_never_delete_count = len(opponent_pool.never_delete)

    # Trigger prune by adding another agent
    opponent_pool.add_agent(sac_agent)

    # never_delete agent should still be present
    assert never_delete_id in opponent_pool.get_agent_ids()
    assert len(opponent_pool.never_delete) == initial_never_delete_count

    # A milestone should have been removed instead
    assert len(opponent_pool.milestones) < len(milestone_ids)


def test_never_delete_combined_with_milestone(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    """An agent can be both milestone and never_delete."""
    agent_id, _ = opponent_pool.add_agent(
        sac_agent, is_milestone=True, never_delete=True)

    assert agent_id in opponent_pool.milestones
    assert agent_id in opponent_pool.never_delete


def test_prune_raises_when_all_never_delete(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    """Pruning should raise RuntimeError when all agents are never_delete."""
    # Fill pool with never_delete agents
    for _ in range(opponent_pool.max_pool_size):
        opponent_pool.add_agent(sac_agent, never_delete=True)

    # Trying to add another should raise RuntimeError during prune
    with pytest.raises(RuntimeError, match="all agents are marked as never_delete"):
        opponent_pool.add_agent(sac_agent)


def test_weak_strong_baseline_never_removed(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    """Simulates the weak/strong baseline scenario - these should never be removed."""
    # Add weak and strong as never_delete (simulating train_league.py behavior)
    weak_id, _ = opponent_pool.add_agent(sac_agent, never_delete=True)  # weak
    strong_id, _ = opponent_pool.add_agent(
        sac_agent, never_delete=True)  # strong

    # Fill rest of pool with regular agents
    for _ in range(opponent_pool.max_pool_size - 2):
        opponent_pool.add_agent(sac_agent)

    # Simulate heavy pruning pressure (many new agents added)
    for _ in range(20):
        opponent_pool.add_agent(sac_agent)

    # Weak and strong should still be in pool
    assert weak_id in opponent_pool.get_agent_ids()
    assert strong_id in opponent_pool.get_agent_ids()
    assert weak_id in opponent_pool.never_delete
    assert strong_id in opponent_pool.never_delete


def test_prune_priority_order(opponent_pool: OpponentPool, sac_agent: SACAgent) -> None:
    """Test that prune follows correct priority: regular < milestone < never_delete."""
    # Add one of each type
    never_delete_id, _ = opponent_pool.add_agent(sac_agent, never_delete=True)
    milestone_id, _ = opponent_pool.add_agent(sac_agent, is_milestone=True)

    # Fill remaining with regular agents to reach capacity
    for _ in range(opponent_pool.max_pool_size - 2):
        opponent_pool.add_agent(sac_agent)

    # Pool is now at capacity
    assert len(opponent_pool.agents) == opponent_pool.max_pool_size
    initial_milestones = len(opponent_pool.milestones)
    initial_never_delete = len(opponent_pool.never_delete)

    # Prune once - should remove a regular agent (not milestone or never_delete)
    _, clean_flag = opponent_pool.add_agent(sac_agent)
    assert clean_flag is True  # Prune happened

    # never_delete and milestone counts should be unchanged
    assert len(opponent_pool.never_delete) == initial_never_delete
    assert len(opponent_pool.milestones) == initial_milestones

    # Both special agents should still be present
    assert never_delete_id in opponent_pool.get_agent_ids()
    assert milestone_id in opponent_pool.get_agent_ids()
