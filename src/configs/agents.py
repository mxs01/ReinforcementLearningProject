"""
@fileoverview: Module that contains all dataclass configurations for the agents.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AgentConfig:
    """Base Configuration dataclass for Agents
    Attributes:
            agent_mode (str): Mode of the agent (e.g., 'SAC', 'DQN', etc.)
            agent_filename (str): Name of the file for logging purposes.
            train_from_checkpoint (bool): Whether to train from a checkpoint (optional, for training only).
            load_model_path (Optional[str]): Path to the checkpoint to load (optional, for training only).
    """

    agent_mode: str
    agent_filename: str
    train_from_checkpoint: bool = field(default=False, kw_only=True)
    load_model_path: Optional[str] = field(default=None, kw_only=True)
    eval_frequency: int = field(default=1000, kw_only=True)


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
    """

    alpha: float = 0.2
    log_lower_bound: float = -20.0
    log_upper_bound: float = 2.0
    auto_alpha: bool = True
    alpha_init: float = 0.2
    alpha_lr: float = 3e-4
    target_entropy: Optional[float] = None

# Todo delete
@dataclass
class TD3AgentConfig(AgentCriticConfig):
    """Configuration dataclass for TD3 Agent

    Attributes:
        exploration_noise (float): Standard deviation for the Gaussian exploration noise.
        policy_noise (float): Standard deviation of the noise added to the actions.
        noise_clip (float): Maximum value to clip the target policy noise.
        policy_update_freq (int): Frequency to update the policy network and the target networks.
        alpha_bc (float): Scaling factor for BC.
        eps_ppo (float): threshold for PPO.
    """

    exploration_noise: float = 0.1
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_update_freq: int = 2
    alpha_bc: float = 2.5
    eps_ppo: float = 0.2
    alpha_entropy: float = 0.01
    
@dataclass
class PL_TD3AgentConfig(AgentCriticConfig):
    """Configuration dataclass for TD3 Agent

    Attributes:
        update_frequency(int): Frequency of target network updates.
        exploration_noise (float): Standard deviation for the Gaussian exploration noise.
        policy_noise (float): Standard deviation of noise added to actions from target policy.
        noise_clip (float): Maximum noise value added to actions to actions from target policy.
    """

    update_frequency: int = 30
    exploration_noise: float = 0.1
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    

@dataclass
class A_TD3AgentConfig(AgentCriticConfig):
    """Configuration dataclass for TD3 Agent

    Attributes:
        update_frequency(int): Frequency of target network updates.
        exploration_noise (float): Standard deviation for the Gaussian exploration noise.
        policy_noise (float): Standard deviation of noise added to actions from target policy.
        noise_clip (float): Maximum noise value added to actions to actions from target policy.
    """

    update_frequency: int = 30
    exploration_noise: float = 0.1
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    
# Todo delete
@dataclass
class TD3_BC_PPO_LOSS_AgentConfig(AgentCriticConfig):
    """Configuration dataclass for TD3_BC_PPO_LOSS Agent

    Attributes:
        exploration_noise (float): Standard deviation for the Gaussian exploration noise.
        policy_noise (float): Standard deviation of the noise added to the actions.
        noise_clip (float): Maximum value to clip the target policy noise.
        policy_update_freq (int): Frequency to update the policy network and the target networks.
        alpha_bc (float): Scaling factor for BC.
        eps_ppo (float): threshold for PPO.
    """

    exploration_noise: float = 0.1
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_update_freq: int = 2
    alpha_bc: float = 2.5
    eps_ppo: float = 0.2


@dataclass
class Checkpoint:
    agent_config: AgentConfig
    networks_state_dict: dict
    optimizers_state_dict: dict
    action_dim: tuple
    state_dim: tuple
