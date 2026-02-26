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
    hidden_sizes: list[int] = field(default_factory=lambda: [256, 256])
    epsilon: float = 1e-6
    q_value_clip: float = 100.0
    grad_clip_norm: float = 1.0
    normalize_rewards: bool = True
    lr_warmup_steps: int = 1000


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
    log_lower_bound: float = -5.0
    log_upper_bound: float = 2.0
    auto_alpha: bool = True
    alpha_init: float = 0.5
    alpha_lr: float = 1e-4
    target_entropy: Optional[float] = None


@dataclass
class DistributionalSACAgentConfig(SACAgentConfig):
    """Configuration dataclass for Distributional SAC Agent

    Attributes:
        num_quantiles (int): Number of quantiles to represent the return distribution.
        risk_distortion (str): Risk distortion mode for the actor objective.
            "neutral" (default): standard expected-value (uniform quantile weights).
            "power": g(τ) = τ^η — risk-seeking when η > 1 (convex distortion).
            "cvar": upper CVaR(alpha) -- mean of top-alpha fraction of quantiles.
            "wang": Wang transform g(τ) = Φ(Φ⁻¹(τ) - β) — risk-seeking when β > 0.
        risk_param (float): Parameter for the chosen distortion function.
            power: η (>1 = risk-seeking, 1 = neutral). Default 1.0.
            cvar: alpha in (0, 1] fraction of upper quantiles to keep. Default 1.0 (= all).
            wang: β shift (>0 = risk-seeking, 0 = neutral). Default 0.0.
        risk_schedule (bool): If True, linearly anneal risk_param from its neutral
            value toward the configured target over ``risk_schedule_steps`` training steps.
        risk_schedule_steps (int): Number of training steps over which to anneal.
    """

    num_quantiles: int = 32
    risk_distortion: str = "neutral"
    risk_param: float = 1.0
    risk_schedule: bool = False
    risk_schedule_steps: int = 2_000_000


@dataclass
class TD3AgentConfig(AgentCriticConfig):
    """Configuration dataclass for TD3 Agent

    Attributes:
        exploration_noise (float): Standard deviation for the Gaussian exploration noise.
        policy_noise (float): Standard deviation of the noise added to the actions.
        noise_clip (float): Maximum value to clip the target policy noise.
        update_frequency (int): Frequency to update the policy network and the target networks.
    """

    exploration_noise: float = 0.1
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    update_frequency: int = 2


@dataclass
class A_TD3AgentConfig(AgentCriticConfig):
    """Configuration dataclass for A-TD3 Agent

    Attributes:
        update_frequency(int): Frequency of target network updates.
        exploration_noise (float): Standard deviation for the Gaussian exploration noise.
        policy_noise (float): Standard deviation of noise added to actions from target policy.
        noise_clip (float): Maximum noise value added to actions to actions from target policy.
        adaptive_weights_actor (bool): Bool to enable adaptive weights for actor updates.
        smoothing_coeff_beta_actor (float): Smoothing coefficient of exponentially weighted average for actor updates in A-TD3.
        actor_weight_xi1 (float): Truncation factor (min) for actor updates in A-TD3.
        actor_weight_xi2 (float): Truncation factor (max) for actor updates in A-TD3.
        adaptive_weights_critic (bool): Bool to enable adaptive weights for critic updates for A-TD3.
        smoothing_coeff_beta_critic (float): Smoothing coefficient of exponentially weighted average for critic updates in A-TD3.
        critic_weight_eta1 (float): Truncation factor (min) for critic updates in A-TD3.
        critic_weight_eta2 (float): Truncation factor (max) for critic updates in A-TD3.
    """

    update_frequency: int = 30
    exploration_noise: float = 0.1
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    adaptive_weights_actor: bool = False
    smoothing_coeff_beta_actor: float = 0.99
    actor_weight_xi1: float = 0.5
    actor_weight_xi2: float = 1.5
    adaptive_weights_critic: bool = False
    smoothing_coeff_beta_critic: float = 0.99
    critic_weight_eta1: float = 0.5
    critic_weight_eta2: float = 1.5


@dataclass
class PPOAgentConfig(AgentConfig):
    """
    Configuration dataclass for PPO Agent (on-policy).

    Core:
      policy_lr

    PPO hyperparameters:
      gamma, gae_lambda, clip_eps,
      ent_coef, vf_coef,
      ppo_epochs, minibatch_size,
      max_grad_norm,
      log_lower_bound, log_upper_bound,
      epsilon,
      use_tanh_squash, target_kl

    Exploration Noise (train only):
      noise_type: "none" | "white" | "pink" | "ou"
      noise_scale: applied in ENV action space
      noise_beta: spectral exponent (pink only)
      noise_theta: OU mean reversion strength
      noise_sigma: OU diffusion term
      noise_reset_on_done: reset noise state at episode boundaries
    """

    # =========================
    # Core
    # =========================
    policy_lr: float

    # =========================
    # PPO Hyperparameters
    # =========================
    gamma: float = 0.99
    gae_lambda: float = 0.95

    clip_eps: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5

    ppo_epochs: int = 10
    minibatch_size: int = 64
    max_grad_norm: float = 0.5

    log_lower_bound: float = -5.0
    log_upper_bound: float = 0.5
    epsilon: float = 1e-6

    use_tanh_squash: bool = True
    target_kl: Optional[float] = None

    noise_type: str = "none"          # "none" | "white" | "pink" | "ou"
    noise_scale: float = 0.0          # ENV-space scaling

    # Pink parameters
    noise_beta: float = 1.0           # 1.0 = "classical" pink

    # OU parameters
    noise_theta: float = 0.15
    noise_sigma: float = 0.2

    noise_reset_on_done: bool = True


@dataclass
class Checkpoint:
    agent_config: AgentConfig
    networks_state_dict: dict
    optimizers_state_dict: dict
    action_dim: tuple
    state_dim: tuple
