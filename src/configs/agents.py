"""
@fileoverview: Module that contains all dataclass configurations for the agents.
"""

from dataclasses import dataclass
from typing import Optional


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
        auto_alpha (bool): Enable automatic entropy temperature tuning.
        alpha_init (float): Initial entropy temperature when auto tuning is enabled.
        alpha_lr (float): Learning rate for the temperature optimizer.
        target_entropy (Optional[float]): Target entropy. Defaults to -action_dim when None.
        grad_clip_norm (float): Maximum gradient norm for gradient clipping. 0 disables clipping.
        alpha_min (float): Minimum value for the entropy temperature alpha to prevent exploration collapse.
        reward_clip (float): Maximum absolute reward value. Rewards are clipped to [-reward_clip, reward_clip]. 0 disables clipping.
    """

    alpha: float = 0.2
    log_lower_bound: float = -20.0
    log_upper_bound: float = 2.0
    auto_alpha: bool = True
    alpha_init: float = 0.2
    alpha_lr: float = 3e-4
    target_entropy: Optional[float] = None
    grad_clip_norm: float = 1.0
    alpha_min: float = 0.01
    reward_clip: float = 10.0


@dataclass
class TD3AgentConfig(AgentCriticConfig):
    """Configuration dataclass for TD3 Agent

    Attributes:
        alpha (float): Entropy regularization coefficient
        log_lower_bound (float): Lower bound for log standard deviation
        log_upper_bound (float): Upper bound for log standard deviation
    """

    exploration_noise: float = 0.1
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_update_freq: int = 2


@dataclass
class Checkpoint:
    agent_config: AgentConfig
    networks_state_dict: dict
    optimizers_state_dict: dict
    action_dim: tuple
    state_dim: tuple
