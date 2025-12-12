"""
@fileoverview: Factory Module for Dynamic RL Agent Initialization
"""

import importlib
import pkgutil

import torch.nn as nn
from utils.custom_parser import AgentConfig, OpponentConfig
import gymnasium as gym
from agents import AbstractAgent
from agents import __path__ as agents_path

# Registry to hold all available RL Agents
AGENT_REGISTRY: dict[str, nn.Module] = {}


def fill_agent_registry_dynamically() -> None:
    """Utility Method to dynamically fill registry with all models from agents module. It ignores the factory file."""
    for model in pkgutil.iter_modules(agents_path):
        # skip the factory module
        if model.name == __file__.split("/")[-1].replace(".py", ""):
            continue

        # import the module dynamically
        module = importlib.import_module(f"agents.{model.name}")

        # iterate over all attributes in the module
        for subclass in dir(module):
            rl_agent = getattr(module, subclass)

            # check if the attribute is a subclass of nn.Module and not nn.Module itself
            if isinstance(rl_agent, type) and issubclass(rl_agent, AbstractAgent) and rl_agent is not AbstractAgent:
                AGENT_REGISTRY[model.name] = rl_agent


fill_agent_registry_dynamically()
print(AGENT_REGISTRY)


def init_agent(agent_config: AgentConfig, opponent_config: OpponentConfig, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> AbstractAgent:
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
    mode = agent_config.agent_mode.upper()
    try:
        agent_class = AGENT_REGISTRY[mode]
    except KeyError:
        raise ValueError(
            f"Agent mode '{mode}' is not recognized. Available agents: {list(AGENT_REGISTRY.keys())}")
    return agent_class(state_dim=state_dim, action_dim=action_dim, agent_config=agent_config, opponent_config=opponent_config, train_env=train_env, eval_env=eval_env)


if __name__ == "__main__":
    fill_agent_registry_dynamically()
    print(AGENT_REGISTRY)
