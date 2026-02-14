"""
@fileoverview: Factory Module for Dynamic RL Agent Initialization
"""

import importlib
import pkgutil
from typing import Optional

from configs.agents import Checkpoint
import gymnasium as gym
import torch.nn as nn
from utils.custom_parser import AgentConfig, SACAgentConfig, TD3AgentConfig, TD3_BC_PPO_LOSS_AgentConfig, PL_TD3AgentConfig, A_TD3AgentConfig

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
    if mode == "TD3_BC_PPO_LOSS":
        return TD3_BC_PPO_LOSS_AgentConfig(**agent_dict)
    if mode == "PL_TD3":
        return PL_TD3AgentConfig(**agent_dict)
    if mode == "A_TD3":
        return A_TD3AgentConfig(**agent_dict)
    else:
        return AgentConfig(**agent_dict)


def init_agent(agent_config: AgentConfig | dict, state_dim: tuple, action_dim: tuple, train_env: Optional[gym.Env], eval_env: Optional[gym.Env], checkpoint: Checkpoint=None) -> AbstractAgent:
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
    agent = agent_class(agent_config=agent_config, state_dim=state_dim, action_dim=action_dim,
                        train_env=train_env, eval_env=eval_env)
    if checkpoint is not None:
        agent.load_checkpoint(checkpoint)
    return agent


if __name__ == "__main__":
    fill_agent_registry_dynamically()
    print(AGENT_REGISTRY)
