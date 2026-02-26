"""
@fileoverview: Module that contains all dataclass configurations for the agents.

Each field can have metadata with:
- "help": CLI argument description
- "choices": List of valid values or a callable returning such a list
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

    agent_mode: str = field(metadata={"help": "Mode of the agent (e.g., 'SAC', 'TD3', 'PPO')"})
    agent_filename: str = field(metadata={"help": "Name of the file for logging purposes"})
    train_from_checkpoint: bool = field(
        default=False,
        kw_only=True,
        metadata={"help": "Whether to train from a checkpoint"},
    )
    load_model_path: Optional[str] = field(
        default=None,
        kw_only=True,
        metadata={"help": "Path to the checkpoint to load"},
    )
    eval_frequency: int = field(
        default=1000,
        kw_only=True,
        metadata={"help": "Frequency (in steps) to evaluate the agent during training"},
    )


@dataclass
class AgentCriticConfig(AgentConfig):
    """Configuration dataclass for Actor Critic Agents

    Attributes:
        policy_lr (float): Learning rate for the policy network
        critic_lr (float): Learning rate for the critic networks
        gamma (float): Discount factor for future rewards
        tau (float): Polyak averaging factor for target network updates
    """

    policy_lr: float = field(metadata={"help": "Learning rate for the policy optimizer"})
    critic_lr: float = field(metadata={"help": "Learning rate for the critic optimizer"})
    gamma: float = field(metadata={"help": "Discount factor for future rewards"})
    tau: float = field(metadata={"help": "Polyak averaging factor for target network updates"})
    hidden_sizes: list[int] = field(
        default_factory=lambda: [256, 256],
        metadata={"help": "Hidden layer sizes for actor/critic networks (e.g., 256 256)"},
    )
    epsilon: float = field(
        default=1e-6,
        metadata={"help": "Small constant for numerical stability"},
    )
    q_value_clip: float = field(
        default=100.0,
        metadata={"help": "Maximum absolute value to clip Q-values"},
    )
    grad_clip_norm: float = field(
        default=1.0,
        metadata={"help": "Maximum gradient norm for gradient clipping"},
    )
    normalize_rewards: bool = field(
        default=True,
        metadata={"help": "Enable running reward normalization"},
    )
    lr_warmup_steps: int = field(
        default=1000,
        metadata={"help": "Number of linear warmup steps for learning rate schedulers (0 to disable)"},
    )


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

    alpha: float = field(
        default=0.2,
        metadata={"help": "Fixed entropy temperature (used when auto_alpha is off)"},
    )
    hidden_sizes: list[int] = field(
        default_factory=lambda: [256, 256],
        metadata={"help": "Hidden layer sizes for actor/critic networks (e.g., 256 256)"},
    )
    log_lower_bound: float = field(
        default=-5.0,
        metadata={"help": "Lower bound for log standard deviation"},
    )
    log_upper_bound: float = field(
        default=2.0,
        metadata={"help": "Upper bound for log standard deviation"},
    )
    auto_alpha: bool = field(
        default=True,
        metadata={"help": "Enable automatic entropy temperature tuning"},
    )
    alpha_init: float = field(
        default=0.5,
        metadata={"help": "Initial alpha value for automatic tuning"},
    )
    alpha_lr: float = field(
        default=1e-4,
        metadata={"help": "Learning rate for the alpha optimizer"},
    )
    target_entropy: Optional[float] = field(
        default=None,
        metadata={"help": "Target entropy for auto alpha. Defaults to -0.5 * action_dim"},
    )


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

    num_quantiles: int = field(
        default=32,
        metadata={"help": "Number of quantiles for the distributional critic"},
    )
    risk_distortion: str = field(
        default="neutral",
        metadata={
            "help": "Risk distortion mode: 'neutral', 'power', 'cvar', or 'wang'",
            # Lazy import to avoid circular dependency with risk_models
            "choices": lambda: __import__("risk_models").available_distortions(),
        },
    )
    risk_param: float = field(
        default=1.0,
        metadata={"help": "Parameter for risk distortion. power: eta (>1 risk-seeking). cvar: alpha in (0,1]. wang: beta (>0 risk-seeking)"},
    )
    risk_schedule: bool = field(
        default=False,
        metadata={"help": "Linearly anneal risk_param from neutral toward target over risk_schedule_steps"},
    )
    risk_schedule_steps: int = field(
        default=2_000_000,
        metadata={"help": "Number of training steps over which to anneal the risk parameter"},
    )


@dataclass
class TD3AgentConfig(AgentCriticConfig):
    """Configuration dataclass for TD3 Agent

    Attributes:
        exploration_noise (float): Standard deviation for the Gaussian exploration noise.
        policy_noise (float): Standard deviation of the noise added to the actions.
        noise_clip (float): Maximum value to clip the target policy noise.
        update_frequency (int): Frequency to update the policy network and the target networks.
    """

    exploration_noise: float = field(
        default=0.1,
        metadata={"help": "Standard deviation of Gaussian exploration noise"},
    )
    policy_noise: float = field(
        default=0.2,
        metadata={"help": "Standard deviation of noise added to actions from target policy"},
    )
    noise_clip: float = field(
        default=0.5,
        metadata={"help": "Maximum noise value added to actions from target policy"},
    )
    update_frequency: int = field(
        default=2,
        metadata={"help": "Frequency of policy and target network updates"},
    )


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

    update_frequency: int = field(
        default=30,
        metadata={"help": "Frequency of policy and target network updates"},
    )
    exploration_noise: float = field(
        default=0.1,
        metadata={"help": "Standard deviation of Gaussian exploration noise"},
    )
    policy_noise: float = field(
        default=0.2,
        metadata={"help": "Standard deviation of noise added to actions from target policy"},
    )
    noise_clip: float = field(
        default=0.5,
        metadata={"help": "Maximum noise value added to actions from target policy"},
    )
    adaptive_weights_actor: bool = field(
        default=False,
        metadata={"help": "Enable adaptive weights for actor updates (A-TD3)"},
    )
    smoothing_coeff_beta_actor: float = field(
        default=0.99,
        metadata={"help": "Smoothing coefficient for exponentially weighted average (actor)"},
    )
    actor_weight_xi1: float = field(
        default=0.5,
        metadata={"help": "Truncation factor (min) for actor updates in A-TD3"},
    )
    actor_weight_xi2: float = field(
        default=1.5,
        metadata={"help": "Truncation factor (max) for actor updates in A-TD3"},
    )
    adaptive_weights_critic: bool = field(
        default=False,
        metadata={"help": "Enable adaptive weights for critic updates (A-TD3)"},
    )
    smoothing_coeff_beta_critic: float = field(
        default=0.99,
        metadata={"help": "Smoothing coefficient for exponentially weighted average (critic)"},
    )
    critic_weight_eta1: float = field(
        default=0.5,
        metadata={"help": "Truncation factor (min) for critic updates in A-TD3"},
    )
    critic_weight_eta2: float = field(
        default=1.5,
        metadata={"help": "Truncation factor (max) for critic updates in A-TD3"},
    )


@dataclass
class PPOAgentConfig(AgentConfig):
    """Configuration dataclass for PPO Agent

    Attributes:
        policy_lr (float): Learning rate for the policy network.
        gamma (float): Discount factor.
        gae_lambda (float): Lambda parameter for generalized advantage estimation.
        clip_eps (float): PPO clipping parameter.
        ent_coef (float): Entropy regularization coefficient.
        vf_coef (float): Value function loss coefficient.
        ppo_epochs (int): Number of PPO optimization epochs per update.
        minibatch_size (int): Minibatch size for PPO updates.
        max_grad_norm (float): Gradient clipping norm.
        log_lower_bound (float): Lower bound for log standard deviation.
        log_upper_bound (float): Upper bound for log standard deviation.
        epsilon (float): Numerical stability constant.
        hidden_sizes (list[int]): Hidden layer sizes for actor and critic networks.
        use_tanh_squash (bool): Enable tanh squashing in actor output.
        target_kl (Optional[float]): Target KL divergence for early stopping.
        noise_type (str): Exploration noise type ("none", "white", "pink", "ou").
        noise_scale (float): Exploration noise scale in environment action space.
        noise_beta (float): Spectral exponent for pink noise.
        noise_theta (float): OU noise mean reversion strength.
        noise_sigma (float): OU noise diffusion term.
        noise_reset_on_done (bool): Reset noise state when episode terminates.
    """

    policy_lr: float = field(
        metadata={"help": "Learning rate for the policy network"},
    )
    gamma: float = field(
        default=0.99,
        metadata={"help": "Discount factor"},
    )
    gae_lambda: float = field(
        default=0.95,
        metadata={"help": "Lambda parameter for GAE"},
    )
    clip_eps: float = field(
        default=0.2,
        metadata={"help": "PPO clipping parameter"},
    )
    ent_coef: float = field(
        default=0.0,
        metadata={"help": "Entropy regularization coefficient"},
    )
    vf_coef: float = field(
        default=0.5,
        metadata={"help": "Value function loss coefficient"},
    )
    ppo_epochs: int = field(
        default=10,
        metadata={"help": "Number of PPO optimization epochs per update"},
    )
    minibatch_size: int = field(
        default=64,
        metadata={"help": "Minibatch size for PPO updates"},
    )
    max_grad_norm: float = field(
        default=0.5,
        metadata={"help": "Gradient clipping norm"},
    )
    log_lower_bound: float = field(
        default=-5.0,
        metadata={"help": "Lower bound for log standard deviation"},
    )
    log_upper_bound: float = field(
        default=0.5,
        metadata={"help": "Upper bound for log standard deviation"},
    )
    epsilon: float = field(
        default=1e-6,
        metadata={"help": "Numerical epsilon for stability"},
    )
    hidden_sizes: list[int] = field(
        default_factory=lambda: [256, 256],
        metadata={"help": "Hidden layer sizes for actor and critic networks"},
    )
    use_tanh_squash: bool = field(
        default=True,
        metadata={"help": "Enable tanh squashing in actor output"},
    )
    target_kl: Optional[float] = field(
        default=None,
        metadata={"help": "Target KL divergence for early stopping"},
    )
    noise_type: str = field(
        default="none",
        metadata={"help": "Exploration noise type: 'none', 'white', 'pink', or 'ou'"},
    )
    noise_scale: float = field(
        default=0.0,
        metadata={"help": "Exploration noise scale in environment action space"},
    )
    noise_beta: float = field(
        default=1.0,
        metadata={"help": "Spectral exponent for pink noise"},
    )
    noise_theta: float = field(
        default=0.15,
        metadata={"help": "OU noise mean reversion strength"},
    )
    noise_sigma: float = field(
        default=0.2,
        metadata={"help": "OU noise diffusion term"},
    )
    noise_reset_on_done: bool = field(
        default=True,
        metadata={"help": "Reset noise state when episode terminates"},
    )


@dataclass
class Checkpoint:
    """Data modell for a checkpoint stored on W&B."""

    agent_config: AgentConfig
    networks_state_dict: dict
    optimizers_state_dict: dict
    action_dim: tuple
    state_dim: tuple
