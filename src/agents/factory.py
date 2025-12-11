import torch.nn as nn
from .SAC import SACAgent

AGENT_REGISTRY: dict[str, nn.Module] = {
    "SAC": SACAgent,
}

def init_agent(agent_mode: str, state_dim: tuple, action_dim: tuple) -> nn.Module:
    """Dynamic Initialization for RL Agent based on string

    Args:
        agent_mode (str): name of rl_agent
        state_dim (tuple): state dimension
        action_dim (tuple): actions shape

    Raises:
        ValueError: Error if agent_mode is not in registry.

    Returns:
        nn.Module: Initialized RL Agent
    """
    try:
        agent_class = AGENT_REGISTRY[agent_mode]
    except KeyError:
        raise ValueError(
            f"Agent mode '{agent_mode}' is not recognized. Available agents: {list(AgentRegistry.keys())}"
        )
    return agent_class(state_dim, action_dim)
