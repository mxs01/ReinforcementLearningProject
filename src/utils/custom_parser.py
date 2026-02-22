"""
@fileoverview: Custom Argument Parser for Training and Evaluation to ensure DRY principles.
"""

from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
import logging
from utils.constants import AVAILABLE_AGENTS, AVAILABLE_LOG_LEVELS, AVAILABLE_REPLAY_BUFFERS, OPPONENTS_MODEL_DIR
from risk_models import available_distortions
from configs import (
    ReplayBufferConfig,
    RolloutBufferConfig,
    TrainingConfig,
    EvalConfig,
    AgentConfig,
    SACAgentConfig,
    TD3AgentConfig,
    A_TD3AgentConfig,
    DistributionalSACAgentConfig,
    PPOAgentConfig,
    LeagueTrainingConfig,
    create_agent_config,
)
from utils.constants import DOWNLOADED_MODELS_DIR
from dataclasses import fields


class BaseCLIParser(ArgumentParser, ABC):
    def __init__(self, description: str):
        super().__init__(description=description)
        self.add_argument("--no_display", action="store_true", default=False, help="Flag to disable environment rendering during evaluation.")
        # logging arguments
        self.add_argument("--log_level", type=str, choices=AVAILABLE_LOG_LEVELS, default="INFO", help="Logging level as string.")
        # the file logging configuration can be found in constants.py
        self.add_argument("--file_logging", action="store_true", default=False, help="Enable logging to a file. Defaults to False")

        self.add_argument("--agent_filename", type=str, default="agent", help="Name of the file for logging purposes.")

        self.add_argument("--opponent_model_dir", type=str, default=OPPONENTS_MODEL_DIR, help="Path to the directory containing opponent models.")
        self.add_argument("--opponent_model_filename", type=str, default="SAC.pth", help="Filename of the opponent model to use.")
        self.add_argument("--apply_custom_opponent", action="store_true", default=False, help="Flag to apply a custom trained opponent in the environment.")

    @abstractmethod
    def parse_to_dataclass(self) -> Namespace:
        raise NotImplementedError("This method should be implemented in subclasses.")


class TrainingCLIParser(BaseCLIParser):
    def __init__(self):
        super().__init__(description="Argument Parser for the training script.")
        # Add training specific arguments here
        # e.g. self.add_argument('--agent_mode', type=str, choices=AVAILABLE_AGENTS, required=False, help='Mode of the agent.')
        # Add other training specific arguments as needed
        # model specific arguments

        self.add_argument("--num_workers", type=int, default=4, help="Number of workers.")

        # --- general/off-policy hyperparameters (existing) ---
        self.add_argument("--batch_size", type=int, default=128, help="Batch size for training.")
        self.add_argument("--policy_lr", type=float, default=1e-4, help="Learning rate for the policy optimizer (lower than critic_lr to stabilize training).")
        self.add_argument("--critic_lr", type=float, default=3e-4, help="Learning rate for the critic optimizer.")
        self.add_argument("--tau", type=float, default=0.002, help="Polyak averaging factor for target network updates.")
        self.add_argument("--gamma", type=float, default=0.99, help="Discount factor for future rewards.")

        # SAC entropy temperature arguments
        self.add_argument("--alpha", type=float, default=0.2, help="Fixed entropy temperature (used when auto_alpha is off).")
        self.add_argument("--auto_alpha", action="store_true", default=True, help="Enable automatic entropy temperature tuning.")
        self.add_argument("--no_auto_alpha", action="store_false", dest="auto_alpha", help="Disable automatic entropy temperature tuning.")
        self.add_argument("--alpha_init", type=float, default=0.5, help="Initial alpha value for automatic tuning.")
        self.add_argument("--alpha_lr", type=float, default=1e-4, help="Learning rate for the alpha optimizer.")
        self.add_argument("--target_entropy", type=float, default=None, help="Target entropy for auto alpha. Defaults to -0.5 * action_dim.")
        self.add_argument("--log_lower_bound", type=float, default=-5.0, help="Lower bound for log standard deviation.")
        self.add_argument("--log_upper_bound", type=float, default=2.0, help="Upper bound for log standard deviation.")

        self.add_argument("--lr_warmup_steps", type=int, default=1000, help="Number of linear warmup steps for learning rate schedulers (0 to disable).")
        self.add_argument("--warmup_steps", type=int, default=5000, help="Number of warmup steps before training starts.")
        self.add_argument("--timesteps", type=int, default=int(4e6), help="Total number of training timesteps.")
        self.add_argument("--train_frequency", type=int, default=1, help="Frequency of training steps.")
        self.add_argument("--update_frequency", type=int, default=300, help="Frequency of target network updates.")
        self.add_argument("--checkpoint_frequency", type=int, default=50000, help="Frequency (in steps) to save model checkpoints.")
        self.add_argument("--action_repeats", type=int, default=2, help="Number of times to repeat each action in the environment.")

        self.add_argument("--eval_episodes", type=int, default=50, help="Number of evaluation episodes per evaluation call (e.g., at checkpointing).")

        self.add_argument("--seed", type=int, default=0, help="Random seed for reproducible training.")
        self.add_argument("--wandb_group", type=str, default=None, help="W&B group name (e.g., PPO_PhaseA_Weak).")
        self.add_argument("--wandb_name_prefix", type=str, default=None, help="Prefix for W&B run name.")
        # agent training arguments
        # path to saved models
        # self.add_argument("--load_model_path", type=str,
        #                   default=None, help="Path to load trained models from.")

        # self.add_argument("--train_from_checkpoint", action="store_true", default=False,
        #                   help="Flag to indicate whether to train from a checkpoint.")

        self.add_argument("--eval_frequency", type=int, default=5000, help="Frequency (in steps) to evaluate the agent during training.")

        self.add_argument("--exploration_noise", type=float, default=0.1, help="Standard deviation of Gaussian exploration noise.")

        self.add_argument("--policy_noise", type=float, default=0.2, help="Standard deviation of noise added to actions from target policy.")

        self.add_argument("--noise_clip", type=float, default=0.5, help="Maximum noise value added to actions to actions from target policy.")

        self.add_argument("--adaptive_weights_actor", action="store_true", default=False, help="Bool to enable adaptive weights for actor updates for A-TD3.")
        self.add_argument("--smoothing_coeff_beta_actor", type=float, default=0.99, help="Smoothing coefficient of exponentially weighted average for actor updates in A-TD3.")
        self.add_argument("--actor_weight_xi1", type=float, default=0.5, help="Truncation factor (min) for actor updates in A-TD3.")
        self.add_argument("--actor_weight_xi2", type=float, default=1.5, help="Truncation factor (max) for actor updates in A-TD3.")
        self.add_argument("--adaptive_weights_critic", action="store_true", default=False, help="Bool to enable adaptive weights for critic updates for A-TD3.")
        self.add_argument("--smoothing_coeff_beta_critic", type=float, default=0.99, help="Smoothing coefficient of exponentially weighted average for critic updates in A-TD3.")
        self.add_argument("--critic_weight_eta1", type=float, default=0.5, help="Truncation factor (min) for critic updates in A-TD3.")
        self.add_argument("--critic_weight_eta2", type=float, default=1.5, help="Truncation factor (max) for critic updates in A-TD3.")

        self.add_argument("--agent_mode", type=str, default="TD3", required=False, help="Mode of the agent. (filename without .py)")
        self.add_argument("--hidden_sizes", type=int, nargs="+", default=None, help="Hidden layer sizes for actor/critic networks. E.g. --hidden_sizes 256 256")

        # Distributional SAC arguments
        self.add_argument("--num_quantiles", type=int, default=32, help="Number of quantiles for the distributional critic (default: 32).")
        self.add_argument(
            "--risk_distortion",
            type=str,
            choices=available_distortions(),
            default="neutral",
            help="Risk distortion mode for Distributional SAC actor objective. "
            "'neutral': standard expected value. "
            "'power': g(tau)=tau^eta, eta>1 is risk-seeking. "
            "'cvar': upper CVaR(alpha), mean of top-alpha fraction. "
            "'wang': Wang transform g(tau)=Phi(Phi^-1(tau)-beta), beta>0 for risk-seeking.",
        )
        self.add_argument(
            "--risk_param",
            type=float,
            default=1.0,
            help="Parameter for the risk distortion function. power: eta (>1 risk-seeking). cvar: alpha in (0,1]. wang: beta (>0 risk-seeking).",
        )
        self.add_argument("--risk_schedule", action="store_true", default=False, help="Linearly anneal risk_param from neutral toward target over risk_schedule_steps.")
        self.add_argument("--risk_schedule_steps", type=int, default=2_000_000, help="Number of training steps over which to anneal the risk parameter.")

        # replay buffer arguments
        self.add_argument(
            "--replay_buffer",
            type=str,
            choices=AVAILABLE_REPLAY_BUFFERS,
            required=False,
            default="STANDARD",
            help="Type of replay buffer to use.",
        )
        self.add_argument("--buffer_size", type=int, default=1000000, help="Replay buffer size.")

        self.add_argument("--alpha_buffer", type=float, default=0.6, help="Alpha value for per buffer indicating how much priority is used.")

        self.add_argument("--seq_length", type=int, default=1, help="Sequence length sampled from per buffer.")

        # self.add_argument("--bc_pretrain_steps", type=int,
        #                   default=1000000, help="Training steps for Behavior Cloning pre-training.")

        # reward normalization
        self.add_argument(
            "--no_normalize_rewards", action="store_true", default=False, help="Disable running reward normalization (useful in league training with rotating opponents)."
        )

        # optimizer arguments
        self.add_argument("--optimize", action="store_true", default=False, help="Flag to enable Optuna optimization during training.")
        self.add_argument("--n_trials", type=int, default=50, help="Number of trials for Optuna optimization.")

        # --- PPO-specific args  ---
        self.add_argument("--gae_lambda", type=float, default=0.95, help="GAE lambda for PPO.")
        self.add_argument("--clip_eps", type=float, default=0.2, help="PPO clip epsilon.")
        self.add_argument("--ent_coef", type=float, default=0.0, help="Entropy coefficient for PPO.")
        self.add_argument("--vf_coef", type=float, default=0.5, help="Value loss coefficient for PPO.")
        self.add_argument("--ppo_epochs", type=int, default=10, help="Number of PPO epochs per rollout.")
        self.add_argument("--minibatch_size", type=int, default=64, help="Minibatch size for PPO updates.")
        self.add_argument("--max_grad_norm", type=float, default=0.5, help="Gradient clipping norm for PPO.")
        self.add_argument("--epsilon", type=float, default=1e-6, help="Numerical epsilon (tanh/logprob stability).")
        self.add_argument("--use_tanh_squash", action="store_true", default=True, help="Use tanh squashing in PPO actor.")
        self.add_argument("--target_kl", type=float, default=None, help="Optional target KL for early stopping (PPO).")
        # --- Pink Noise (PPO exploration) ---
        self.add_argument("--use_pink_noise", action="store_true", default=False, help="Enable pink noise exploration for PPO (train only).")
        self.add_argument("--pink_scale", type=float, default=0.0, help="Pink noise scale in ENV action space.")
        self.add_argument("--pink_beta", type=float, default=1.0, help="Spectral exponent beta (1.0 ~ pink).")
        self.add_argument("--pink_scale_shoot", type=float, default=0.0, help="Optional smaller scale for shoot dimension (last action dim).")
        self.add_argument("--pink_reset_on_done", action="store_true", default=True, help="Reset pink noise process at episode boundaries.")
        # optional: allow disabling reset explicitly
        self.add_argument("--no_pink_reset_on_done", action="store_false", dest="pink_reset_on_done", help="Do not reset pink noise at episode boundaries.")

        # --- opponent selection ---
        self.add_argument("--resume_path", type=str, default=None, help="Path to a local .pth checkpoint to resume training from.")
        self.add_argument("--opponent_mode", type=str, default="basic", choices=["basic", "trained", "curriculum"], help="Opponent selection mode.")
        self.add_argument("--curriculum", type=str, default=None, help="Curriculum schedule string for opponent sampling.")
        self.add_argument("--selfplay_pool", type=str, default=None, help="Comma-separated list of self-play model paths or a directory.")
        self.add_argument("--selfplay_update_every", type=int, default=200000, help="How often to snapshot/add self-play models.")
        self.add_argument("--selfplay_max_pool", type=int, default=8, help="Max number of self-play models to keep.")

        # --- RolloutBuffer (PPO) args ---
        self.add_argument("--rollout_buffer_name", type=str, default="ROLLOUT_BUFFER", help="Rollout buffer registry key.")
        self.add_argument("--rollout_len", type=int, default=2048, help="Number of steps per PPO rollout.")

    def parse_to_dataclass(self) -> TrainingConfig:
        args = vars(self.parse_args())

        if "agent_mode" not in args or args["agent_mode"] is None:
            raise ValueError("The 'agent_mode' argument is required for training.")

        agent_mode = args.pop("agent_mode")

        if agent_mode not in AVAILABLE_AGENTS:
            logging.error(f"Agent mode '{agent_mode}' is not recognized. Available modes: {list(AVAILABLE_AGENTS)}")
            raise ValueError(f"Agent mode '{agent_mode}' is not recognized. Available modes: {list(AVAILABLE_AGENTS)}")

        # Parse shared optional fields
        hidden_sizes = args.pop("hidden_sizes", None)
        lr_warmup_steps = args.pop("lr_warmup_steps", 1000)
        no_normalize_rewards = args.pop("no_normalize_rewards", False)
        normalize_rewards = not no_normalize_rewards
        train_from_checkpoint = args.pop("train_from_checkpoint", False)
        load_model_path = args.pop("load_model_path", None)
        eval_frequency = args.pop("eval_frequency", 1000)

        if agent_mode == "SAC":
            agent_config = SACAgentConfig(
                agent_mode=agent_mode,
                agent_filename=args["agent_filename"],
                policy_lr=args.pop("policy_lr"),
                critic_lr=args.pop("critic_lr"),
                gamma=args.pop("gamma"),
                tau=args.pop("tau"),
                train_from_checkpoint=train_from_checkpoint,
                load_model_path=load_model_path,
                eval_frequency=eval_frequency,
                alpha=args.pop("alpha", 0.2),
                auto_alpha=args.pop("auto_alpha", True),
                alpha_init=args.pop("alpha_init", 0.5),
                alpha_lr=args.pop("alpha_lr", 1e-4),
                target_entropy=args.pop("target_entropy", None),
                log_lower_bound=args.pop("log_lower_bound", -5.0),
                log_upper_bound=args.pop("log_upper_bound", 2.0),
                lr_warmup_steps=lr_warmup_steps,
                normalize_rewards=normalize_rewards,
            )
            if hidden_sizes is not None:
                agent_config.hidden_sizes = hidden_sizes
        elif agent_mode == "TD3":
            agent_config = TD3AgentConfig(
                agent_mode=agent_mode,
                agent_filename=args["agent_filename"],
                policy_lr=args.pop("policy_lr"),
                critic_lr=args.pop("critic_lr"),
                gamma=args.pop("gamma"),
                tau=args.pop("tau"),
                eval_frequency=eval_frequency,
                update_frequency=args.pop("update_frequency"),
                exploration_noise=args.pop("exploration_noise"),
                policy_noise=args.pop("policy_noise"),
                noise_clip=args.pop("noise_clip"),
                lr_warmup_steps=lr_warmup_steps,
                normalize_rewards=normalize_rewards,
            )
            if hidden_sizes is not None:
                agent_config.hidden_sizes = hidden_sizes
        elif agent_mode == "A_TD3":
            agent_config = A_TD3AgentConfig(
                agent_mode=agent_mode,
                agent_filename=args["agent_filename"],
                policy_lr=args.pop("policy_lr"),
                critic_lr=args.pop("critic_lr"),
                gamma=args.pop("gamma"),
                tau=args.pop("tau"),
                eval_frequency=eval_frequency,
                update_frequency=args.pop("update_frequency"),
                exploration_noise=args.pop("exploration_noise"),
                policy_noise=args.pop("policy_noise"),
                noise_clip=args.pop("noise_clip"),
                adaptive_weights_actor=args.pop("adaptive_weights_actor"),
                smoothing_coeff_beta_actor=args.pop("smoothing_coeff_beta_actor"),
                actor_weight_xi1=args.pop("actor_weight_xi1"),
                actor_weight_xi2=args.pop("actor_weight_xi2"),
                adaptive_weights_critic=args.pop("adaptive_weights_critic"),
                smoothing_coeff_beta_critic=args.pop("smoothing_coeff_beta_critic"),
                critic_weight_eta1=args.pop("critic_weight_eta1"),
                critic_weight_eta2=args.pop("critic_weight_eta2"),
                lr_warmup_steps=lr_warmup_steps,
                normalize_rewards=normalize_rewards,
            )
            if hidden_sizes is not None:
                agent_config.hidden_sizes = hidden_sizes
        elif agent_mode == "DISTRIBUTIONAL_SAC":
            agent_config = DistributionalSACAgentConfig(
                agent_mode=agent_mode,
                agent_filename=args.get("agent_filename", "default_distributional_sac_agent"),
                policy_lr=args.pop("policy_lr"),
                critic_lr=args.pop("critic_lr"),
                gamma=args.pop("gamma"),
                tau=args.pop("tau"),
                eval_frequency=eval_frequency,
                alpha=args.pop("alpha", 0.2),
                auto_alpha=args.pop("auto_alpha", True),
                alpha_init=args.pop("alpha_init", 0.5),
                alpha_lr=args.pop("alpha_lr", 1e-4),
                target_entropy=args.pop("target_entropy", None),
                log_lower_bound=args.pop("log_lower_bound", -5.0),
                log_upper_bound=args.pop("log_upper_bound", 2.0),
                lr_warmup_steps=lr_warmup_steps,
                normalize_rewards=normalize_rewards,
                risk_distortion=args.pop("risk_distortion", "neutral"),
                risk_param=args.pop("risk_param", 1.0),
                risk_schedule=args.pop("risk_schedule", False),
                risk_schedule_steps=args.pop("risk_schedule_steps", 2_000_000),
                num_quantiles=args.pop("num_quantiles", 32),
            )
            if hidden_sizes is not None:
                agent_config.hidden_sizes = hidden_sizes
        elif agent_mode == "PPO":
            _ = args.pop("critic_lr", None)
            agent_config = PPOAgentConfig(
                agent_mode=agent_mode,
                agent_filename=args["agent_filename"],
                policy_lr=args.pop("policy_lr"),
                gamma=args.pop("gamma"),
                gae_lambda=args.pop("gae_lambda"),
                clip_eps=args.pop("clip_eps"),
                ent_coef=args.pop("ent_coef"),
                vf_coef=args.pop("vf_coef"),
                ppo_epochs=args.pop("ppo_epochs"),
                minibatch_size=args.pop("minibatch_size"),
                max_grad_norm=args.pop("max_grad_norm"),
                log_lower_bound=args.pop("log_lower_bound"),
                log_upper_bound=args.pop("log_upper_bound"),
                epsilon=args.pop("epsilon"),
                use_tanh_squash=args.pop("use_tanh_squash"),
                target_kl=args.pop("target_kl"),
                eval_frequency=args.pop("eval_frequency"),
                train_from_checkpoint=args.pop("train_from_checkpoint", False),
                load_model_path=args.pop("load_model_path", None),
                use_pink_noise=args.pop("use_pink_noise"),
                pink_scale=args.pop("pink_scale"),
                pink_beta=args.pop("pink_beta"),
                pink_scale_shoot=args.pop("pink_scale_shoot"),
                pink_reset_on_done=args.pop("pink_reset_on_done"),
            )
        else:
            agent_config = AgentConfig(agent_mode=agent_mode, agent_filename=args["agent_filename"])

        rollout_buffer_config = None
        if agent_mode == "PPO":
            rollout_buffer_config = RolloutBufferConfig(
                buffer_name=args.pop("rollout_buffer_name"),
                rollout_len=args.pop("rollout_len"),
                kwargs={
                    "gamma": getattr(agent_config, "gamma", args.get("gamma", 0.99)),
                    "gae_lambda": getattr(agent_config, "gae_lambda", args.get("gae_lambda", 0.95)),
                },
            )
        else:
            args.pop("gae_lambda", None)
            args.pop("clip_eps", None)
            args.pop("ent_coef", None)
            args.pop("vf_coef", None)
            args.pop("ppo_epochs", None)
            args.pop("minibatch_size", None)
            args.pop("max_grad_norm", None)
            args.pop("log_lower_bound", None)
            args.pop("log_upper_bound", None)
            args.pop("epsilon", None)
            args.pop("use_tanh_squash", None)
            args.pop("target_kl", None)
            args.pop("rollout_buffer_name", None)
            args.pop("rollout_len", None)

        replay_buffer_config = ReplayBufferConfig(
            buffer_name=args.pop("replay_buffer"),
            buffer_size=args.pop("buffer_size"),
            kwargs={},
        )

        unused_keys = set(args.keys() - {f.name for f in fields(TrainingConfig)})
        for key in unused_keys:
            logging.warning(f"Argument '{key}' is not used in TrainingConfig and will be ignored.")
            args.pop(key)

        return TrainingConfig(
            agent=agent_config,
            replay_buffer=replay_buffer_config,
            rollout_buffer=rollout_buffer_config,
            **args,
        )


class EvalCLIParser(BaseCLIParser):
    def __init__(self):
        super().__init__(description="Argument Parser for the evaluation script.")
        # Add evaluation specific arguments here
        self.add_argument("--run_path", type=str, default="53h32nuu", required=False, help="Run path (copied from W&B) to load the trained agent.")

        self.add_argument("--download_dir", type=str, default="./downloaded_models", help="Directory to download the model artifacts.")
        self.add_argument("--tag", type=str, default="best", help="Tag of the artifact to download.")

    def parse_to_dataclass(self) -> EvalConfig:
        known_args, unknown_args = self.parse_known_args()

        if unknown_args:
            logging.warning(f"Unknown arguments are ignored in the eval parser: {unknown_args}")
        args = vars(known_args)
        args.pop("num_workers", None)  # not used for evaluation
        return EvalConfig(**args)


class CompetitionCLIParser(ArgumentParser):
    def __init__(self):
        super().__init__(description="Argument Parser for the competition script.")
        self.add_argument("--path_downloaded_models_dir", type=str, default=DOWNLOADED_MODELS_DIR, help="Path to the directory containing downloaded models.")
        self.add_argument("--model_filename", type=str, default="TD3", help="Model file name to use for the competition.")


class LeagueCLIParser(TrainingCLIParser):
    """CLI Parser for league-based training, inherits training arguments."""

    def __init__(self):
        super().__init__()
        self.description = "Argument Parser for the league-based training script."

        # League-specific arguments
        self.add_argument("--opponent_pool_size", type=int, default=50, help="Size of the opponent pool in the league.")
        self.add_argument("--initial_elo", type=float, default=1000.0, help="Initial Elo rating for agents in the league.")
        self.add_argument("--k_factor", type=float, default=32.0, help="K-factor for Elo rating updates in the league.")
        self.add_argument("--pfsp_epsilon", type=float, default=0.8, help="Epsilon value for PFSP matchmaking in the league.")
        self.add_argument("--main_agent_id", type=int, default=0, help="Agent ID of the main agent in the league.")
        self.add_argument("--main_agent_snapshot_frequency", type=int, default=500, help="Frequency (in episodes) to take snapshots of the main agent.")

        # Main Exploiter settings
        self.add_argument("--main_exploiter_reset_win_rate_threshold", type=float, default=0.7, help="Win rate threshold to reset main exploiter.")
        self.add_argument("--main_exploiter_min_games_before_reset", type=int, default=100, help="Minimum games before resetting main exploiter.")

        # League Exploiter settings
        self.add_argument("--league_exploiter_snapshot_win_rate_threshold", type=float, default=0.7, help="Win rate threshold for league exploiter snapshot.")
        self.add_argument("--league_exploiter_min_games_before_snapshot", type=int, default=200, help="Minimum games before league exploiter snapshot.")

        # Baseline evaluation settings (Hockey-One-v0)
        # self.add_argument("--eval_frequency", type=int, default=10000, help="Frequency (in steps) to run baseline evaluation.")

        # League toggles
        self.add_argument("--enable_main_exploiter", action="store_true", default=False, help="Enable the main exploiter (disabled by default).")
        self.add_argument(
            "--main_avoid_live_exploiters",
            action="store_true",
            default=False,
            help="If set, the MAIN_AGENT will never be matched against live exploiters (PPO stability). Exploiters can still play against main.",
        )
        self.add_argument(
            "--timesteps_main_only",
            action="store_true",
            default=False,
            help="If set, training stops when MAIN_AGENT reaches --timesteps (instead of counting env steps across all workers).",
        )
        self.add_argument("--enable_league_exploiter", action="store_true", default=False, help="Enable the league exploiter (disabled by default).")
        self.add_argument("--enable_exploiters", action="store_true", default=False, help="Enable both exploiters (main and league).")
        self.add_argument("--disable_snapshots", action="store_true", default=False, help="Disable main agent snapshots.")

        self.add_argument(
            "--main_baseline_mix", action="store_true", default=False, help="If set, MAIN_AGENT samples weak/strong baselines with fixed probabilities for stable learning signal."
        )

        self.add_argument("--main_baseline_weak_pct", type=float, default=0.25, help="Probability that MAIN_AGENT plays vs WEAK baseline (only if --main_baseline_mix).")

        self.add_argument("--main_baseline_strong_pct", type=float, default=0.15, help="Probability that MAIN_AGENT plays vs STRONG baseline (only if --main_baseline_mix).")

        self.add_argument(
            "--main_exploiter_snapshot_on_reset",
            action="store_true",
            default=False,
            help="If set, take a snapshot of the MAIN_EXPLOITER right before it resets to main weights. "
            "This snapshot is added to the opponent pool, so MAIN can learn against it (stable, frozen).",
        )
        self.add_argument(
            "--main_live_exploiter_pct",
            type=float,
            default=0.0,
            help="Probability that MAIN plays against the live main_exploiter (before baseline/bandpass).",
        )
        self.add_argument("--main_bandpass_sampling", action="store_true", default=False, help="MAIN samples opponents mainly in a winrate band [low, high], peaked at 0.5.")
        self.add_argument("--main_bandpass_low", type=float, default=0.30)
        self.add_argument("--main_bandpass_high", type=float, default=0.70)
        self.add_argument("--main_bandpass_alpha", type=float, default=2.0)

    def parse_to_dataclass(self) -> LeagueTrainingConfig:
        args = vars(self.parse_args())
        if "agent_mode" not in args or args["agent_mode"] is None:
            raise ValueError("The 'agent_mode' argument is required for training.")

        # Handle enable_exploiters shortcut
        if args.get("enable_exploiters"):
            args["enable_main_exploiter"] = True
            args["enable_league_exploiter"] = True
        args.pop("enable_exploiters", None)

        agent_mode = args.pop("agent_mode")

        if agent_mode not in AVAILABLE_AGENTS:
            logging.error(f"Agent mode '{agent_mode}' is not recognized. Available modes: {list(AVAILABLE_AGENTS)}")
            raise ValueError(f"Agent mode '{agent_mode}' is not recognized. Available modes: {list(AVAILABLE_AGENTS)}")

        # ---- Agent config ----
        agent_config = create_agent_config(agent_mode, args)

        # ---- Rollout buffer config (PPO only) ----
        rollout_buffer_config = None
        if agent_mode.upper() == "PPO":
            rollout_buffer_config = RolloutBufferConfig(
                buffer_name=args.pop("rollout_buffer_name"),
                rollout_len=args.pop("rollout_len"),
                kwargs={
                    "gamma": getattr(agent_config, "gamma", args.get("gamma", 0.99)),
                    "gae_lambda": getattr(agent_config, "gae_lambda", args.get("gae_lambda", 0.95)),
                },
            )
        else:
            # Remove PPO-only args for non-PPO agents
            args.pop("rollout_buffer_name", None)
            args.pop("rollout_len", None)

        # ---- Replay buffer config (off-policy only) ----
        replay_buffer_config = ReplayBufferConfig(
            buffer_name=args.pop("replay_buffer"),
            buffer_size=args.pop("buffer_size"),
        )

        # Remove args that are not fields of LeagueTrainingConfig
        valid_fields = {f.name for f in fields(LeagueTrainingConfig)}
        unused_keys = set(args.keys()) - valid_fields
        for key in unused_keys:
            logging.warning(f"Argument '{key}' is not used in LeagueTrainingConfig and will be ignored.")
            args.pop(key)

        return LeagueTrainingConfig(
            agent=agent_config,
            replay_buffer=replay_buffer_config,
            rollout_buffer=rollout_buffer_config,
            **args,
        )
