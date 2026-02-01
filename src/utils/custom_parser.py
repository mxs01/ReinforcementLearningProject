"""
@fileoverview: Custom Argument Parser for Training and Evaluation to ensure DRY principles.
"""

from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
import logging

from utils.constants import AVAILABLE_AGENTS, AVAILABLE_LOG_LEVELS, AVAILABLE_REPLAY_BUFFERS, OPPONENTS_MODEL_DIR
from utils.constants import DOWNLOADED_MODELS_DIR

from configs import (
    ReplayBufferConfig,
    RolloutBufferConfig,   # NEW
    TrainingConfig,
    EvalConfig,
    AgentConfig,
    SACAgentConfig,
    TD3AgentConfig,
    PPOAgentConfig,        # NEW
)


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

        # --- general/off-policy hyperparameters (existing) ---
        self.add_argument("--batch_size", type=int, default=128, help="Batch size for training.")
        self.add_argument("--policy_lr", type=float, default=0.001, help="Learning rate for the policy optimizer.")
        self.add_argument("--critic_lr", type=float, default=0.001, help="Learning rate for the critic optimizer.")
        self.add_argument("--tau", type=float, default=0.005, help="Polyak averaging factor for target network updates.")
        self.add_argument("--gamma", type=float, default=0.975, help="Discount factor for future rewards.")

        self.add_argument("--warmup_steps", type=int, default=5000, help="Number of warmup steps before training starts.")
        self.add_argument("--timesteps", type=int, default=int(1e6), help="Total number of training timesteps.")
        self.add_argument("--train_frequency", type=int, default=1, help="Frequency of training steps.")
        self.add_argument("--update_frequency", type=int, default=300, help="Frequency of target network updates.")
        self.add_argument("--checkpoint_frequency", type=int, default=500, help="Frequency (in steps) to save model checkpoints.")
        self.add_argument("--action_repeats", type=int, default=2, help="Number of times to repeat each action in the environment.")

        self.add_argument("--eval_episodes", type=int, default=20, help="Number of evaluation episodes per evaluation call (e.g., at checkpointing).")

        self.add_argument("--seed", type=int, default=0, help="Random seed for reproducible training.")
        self.add_argument("--wandb_group", type=str, default=None, help="W&B group name (e.g., PPO_PhaseA_Weak).")
        self.add_argument("--wandb_name_prefix", type=str, default=None, help="Prefix for W&B run name.")
        # agent training arguments
        self.add_argument("--agent_mode", type=str, default="TD3", required=False, help="Mode of the agent. (filename without .py)")

        # replay buffer arguments (off-policy)
        self.add_argument(
            "--replay_buffer",
            type=str,
            choices=AVAILABLE_REPLAY_BUFFERS,
            required=False,
            default="STANDARD",
            help="Type of replay buffer to use.",
        )
        self.add_argument("--buffer_size", type=int, default=1000000, help="Replay buffer size.")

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
        self.add_argument("--log_lower_bound", type=float, default=-5.0, help="Lower clamp for log_std in PPO.")
        self.add_argument("--log_upper_bound", type=float, default=2.0, help="Upper clamp for log_std in PPO.")
        self.add_argument("--epsilon", type=float, default=1e-6, help="Numerical epsilon (tanh/logprob stability).")
        self.add_argument("--use_tanh_squash", action="store_true", default=True, help="Use tanh squashing in PPO actor.")
        self.add_argument("--target_kl", type=float, default=None, help="Optional target KL for early stopping (PPO).")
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

        # --- build agent_config ---
        if agent_mode == "SAC":
            agent_config = SACAgentConfig(
                agent_mode=agent_mode,
                agent_filename=args["agent_filename"],
                policy_lr=args.pop("policy_lr"),
                critic_lr=args.pop("critic_lr"),
                gamma=args.pop("gamma"),
                tau=args.pop("tau"),
            )
            # Remove PPO-only args so TrainingConfig(**args) doesn't see unused junk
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

            rollout_buffer_config = None

        elif agent_mode == "TD3":
            agent_config = TD3AgentConfig(
                agent_mode=agent_mode,
                agent_filename=args["agent_filename"],
                policy_lr=args.pop("policy_lr"),
                critic_lr=args.pop("critic_lr"),
                gamma=args.pop("gamma"),
                tau=args.pop("tau"),
            )
            # Remove PPO-only args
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

            rollout_buffer_config = None

        elif agent_mode == "PPO":
            # PPO does NOT need critic_lr/tau, but it DOES need policy_lr and gamma, etc.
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
            )
            # TD3/SAC-only args not used by PPO
            args.pop("critic_lr", None)
            args.pop("tau", None)

            # Rollout buffer config for PPO
            rollout_buffer_config = RolloutBufferConfig(
                buffer_name=args.pop("rollout_buffer_name"),
                rollout_len=args.pop("rollout_len"),
                kwargs={
                    # keep these here so rollout buffer has exactly what it needs
                    "gamma": agent_config.gamma,
                    "gae_lambda": agent_config.gae_lambda,
                },
            )

        else:
            # Generic fallback (should not really happen if AVAILABLE_AGENTS is correct)
            agent_config = AgentConfig(agent_mode=agent_mode, agent_filename=args["agent_filename"])
            rollout_buffer_config = None

        # --- off-policy replay buffer config (still created; PPO scripts can ignore it) ---
        replay_buffer_config = ReplayBufferConfig(
            buffer_name=args.pop("replay_buffer"),
            buffer_size=args.pop("buffer_size"),
        )

        return TrainingConfig(agent=agent_config, replay_buffer=replay_buffer_config, rollout_buffer=rollout_buffer_config, **args)


class EvalCLIParser(BaseCLIParser):
    def __init__(self):
        super().__init__(description="Argument Parser for the evaluation script.")
        self.add_argument("--run_path", type=str, default="53h32nuu", required=True, help="Run path (copied from W&B) to load the trained agent.")
        self.add_argument("--download_dir", type=str, default="./downloaded_models", help="Directory to download the model artifacts.")
        self.add_argument("--tag", type=str, default="best", help="Tag of the artifact to download.")

    def parse_to_dataclass(self) -> EvalConfig:
        args = vars(self.parse_args())
        return EvalConfig(**args)


class CompetitionCLIParser(ArgumentParser):
    def __init__(self):
        super().__init__(description="Argument Parser for the competition script.")
        self.add_argument("--path_downloaded_models_dir", type=str, default=DOWNLOADED_MODELS_DIR, help="Path to the directory containing downloaded models.")
        self.add_argument("--model_filename", type=str, default="TD3", help="Model file name to use for the competition.")
