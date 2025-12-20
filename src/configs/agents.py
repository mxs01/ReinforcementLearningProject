"""
@fileoverview: Module that contains all dataclass configurations for the agents.
"""

from dataclasses import dataclass


@dataclass
class AgentConfig:
    """Base Configuration dataclass for Agents
    Attributes:
            agent_mode (str): Mode of the agent (e.g., 'SAC', 'DQN', etc.)
            agent_filename (str): Name of the file for logging purposes.
    """

    agent_mode: str
    agent_filename: str


@dataclass
class AgentCriticConfig(AgentConfig):
    """Configuration dataclass for Actor Critic Agents

    Attributes:
        policy_lr (float): Learning rate for the policy network
        critic_lr (float): Learning rate for the critic networks
        value_lr (float): Learning rate for the value network
        gamma (float): Discount factor for future rewards
        tau (float): Polyak averaging factor for target network updates
        alpha (float): Entropy regularization coefficient
        epsilon (float): Small constant for numerical stability
    """

    policy_lr: float
    critic_lr: float
    gamma: float
    tau: float
    epsilon: float = 1e-6


@dataclass
class SACAgentConfig(AgentCriticConfig):
    """Configuration dataclass for SAC Agent

    Attributes:
        alpha (float): Entropy regularization coefficient
        log_lower_bound (float): Lower bound for log standard deviation
        log_upper_bound (float): Upper bound for log standard deviation
    """

    alpha: float = 0.2
    log_lower_bound: float = -20.0
    log_upper_bound: float = 2.0


@dataclass
class Checkpoint:
    agent_config: AgentConfig
    networks_state_dict: dict
    optimizers_state_dict: dict
    action_dim: tuple
    state_dim: tuple
