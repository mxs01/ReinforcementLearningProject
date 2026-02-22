"""
@fileoverview: Registry module for RL Agents. Provides a decorator to register new agents and a dynamic initialization function.
@description: This module defines a registry for RL agents, allowing for dynamic instantiation based on string identifiers. It includes a decorator for registering agents and a utility function to initialize agents from configurations.
"""

import importlib
import pkgutil
from typing import Optional

from configs.agents import Checkpoint, DistributionalSACAgentConfig
import gymnasium as gym
import torch.nn as nn
from configs import AgentConfig, SACAgentConfig, TD3AgentConfig, A_TD3AgentConfig, PPOAgentConfig

from agents import AbstractAgent
from agents import __path__ as agents_path

# Registry to hold all available RL Agents
AGENT_REGISTRY: dict[str, nn.Module] = {}


def register_rl_agent(name: str):
    """Decorator to register a new RL Agent in the AGENT_REGISTRY.

    Usage:
        @register_rl_agent("my_agent")
        class MyAgent(AbstractAgent):
            ...

    Args:
        name: The string identifier for this agent (e.g., "sac", "td3").

    Returns:
        Decorator function that registers the class.

    Raises:
        ValueError: If an agent with the same name is already registered.
    """
    def decorator(cls: type[AbstractAgent]) -> type[AbstractAgent]:
        if name in AGENT_REGISTRY:
            raise ValueError(f"Agent '{name}' is already registered.")
        AGENT_REGISTRY[name] = cls
        return cls
    return decorator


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
    if mode == "A_TD3":
        return A_TD3AgentConfig(**agent_dict)
    if mode == "PPO":
        return PPOAgentConfig(**agent_dict)
    if mode == "DISTRIBUTIONAL_SAC":
        return DistributionalSACAgentConfig(**agent_dict)
    else:
        return AgentConfig(**agent_dict)


def init_agent(
    agent_config: AgentConfig | dict, state_dim: tuple, action_dim: tuple, train_env: Optional[gym.Env], eval_env: Optional[gym.Env], checkpoint: Checkpoint = None
) -> AbstractAgent:
    """Dynamic Initialization for RL Agent based on string

    Args:
        agent_mode (str): name of rl_agent
        state_dim (tuple): dimension of state space
        action_dim (tuple): dimension of action space
        train_env (Optional[gym.Env]): Training environment
        eval_env (Optional[gym.Env]): Evaluation environment
        checkpoint (Optional[Checkpoint], optional): Checkpoint to load the agent from. Defaults to None.

    Raises:
        ValueError: Error if agent_mode is not in registry.

    Returns:
        nn.Module: Initialized RL Agent
    """
    if isinstance(agent_config, dict):
        agent_config = transform_dict_to_agent_config(agent_config)

    mode = agent_config.agent_mode.upper()
    try:
        agent_class: type[AbstractAgent] = AGENT_REGISTRY[mode]
    except KeyError:
        raise ValueError(
            f"Agent mode '{mode}' is not recognized. Available agents: {list(AGENT_REGISTRY.keys())}")
    agent = agent_class(agent_config=agent_config, state_dim=state_dim,
                        action_dim=action_dim, train_env=train_env, eval_env=eval_env)
    if checkpoint is not None:
        agent.load_checkpoint(checkpoint)
    return agent
