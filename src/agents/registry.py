"""
@fileoverview: Factory Module for Dynamic RL Agent Initialization
"""

import importlib
import pkgutil
from typing import Optional

import gymnasium as gym
import torch.nn as nn
from configs import AgentConfig, SACAgentConfig, TD3AgentConfig, PPOAgentConfig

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
                AGENT_REGISTRY[model.name.upper()] = rl_agent


fill_agent_registry_dynamically()


def transform_dict_to_agent_config(agent_dict: dict) -> AgentConfig:
    """Utility Method to transform a dictionary to an AgentConfig dataclass.

    Args:
            agent_dict (dict): Dictionary containing agent configuration.

    Returns:
            AgentConfig: Transformed AgentConfig dataclass.
    """
    mode = agent_dict.get("agent_mode", "").upper()
    if mode == "SAC":
        return SACAgentConfig(**agent_dict)
    if mode == "TD3":
        return TD3AgentConfig(**agent_dict)
    if mode == "PPO":
        return PPOAgentConfig(**agent_dict)
    else:
        return AgentConfig(**agent_dict)


def init_agent(agent_config: AgentConfig | dict, state_dim: tuple, action_dim: tuple, train_env: Optional[gym.Env], eval_env: Optional[gym.Env]) -> AbstractAgent:
    """Dynamic Initialization for RL Agent based on string

    Args:
        agent_mode (str): name of rl_agent

    Raises:
        ValueError: Error if agent_mode is not in registry.

    Returns:
        nn.Module: Initialized RL Agent
    """
    if isinstance(agent_config, dict):
        agent_config = transform_dict_to_agent_config(agent_config)

    mode = agent_config.agent_mode.upper()
    try:
        agent_class = AGENT_REGISTRY[mode]
    except KeyError:
        raise ValueError(f"Agent mode '{mode}' is not recognized. Available agents: {list(AGENT_REGISTRY.keys())}")
    return agent_class(agent_config=agent_config, state_dim=state_dim, action_dim=action_dim, train_env=train_env, eval_env=eval_env)


if __name__ == "__main__":
    fill_agent_registry_dynamically()
    print(AGENT_REGISTRY)
