"""
@fileoverview: Custom Argument Parser for Training and Evaluation to ensure DRY principles.
"""

from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
import logging
from utils.constants import AVAILABLE_AGENTS, AVAILABLE_LOG_LEVELS, AVAILABLE_REPLAY_BUFFERS, OPPONENTS_MODEL_DIR
from configs import ReplayBufferConfig, TrainingConfig, EvalConfig, AgentConfig, SACAgentConfig, TD3AgentConfig, A_TD3AgentConfig
from utils.constants import COMPETITION_DIR
from dataclasses import fields

class BaseCLIParser(ArgumentParser, ABC):
    def __init__(self, description: str):
        super().__init__(description=description)
        self.add_argument("--no_display", action="store_true", default=False,
                          help="Flag to disable environment rendering during evaluation.")
        # logging arguments
        self.add_argument("--log_level", type=str, choices=AVAILABLE_LOG_LEVELS,
                          default="INFO", help="Logging level as string.")
        # the file logging configuration can be found in constants.py
        self.add_argument("--file_logging", action="store_true", default=False,
                          help="Enable logging to a file. Defaults to False")

        self.add_argument("--agent_filename", type=str, default="agent",
                          help="Name of the file for logging purposes.")

        self.add_argument("--opponent_model_dir", type=str, default=OPPONENTS_MODEL_DIR,
                          help="Path to the directory containing opponent models.")
        self.add_argument("--opponent_model_filename", type=str,
                          default="SAC.pth", help="Filename of the opponent model to use.")
        self.add_argument("--apply_custom_opponent", action="store_true", default=False,
                          help="Flag to apply a custom trained opponent in the environment.")
        
        self.add_argument("--num_workers", type=int, default=4, help="Number of workers.")

    @abstractmethod
    def parse_to_dataclass(self) -> Namespace:
        raise NotImplementedError(
            "This method should be implemented in subclasses.")


class TrainingCLIParser(BaseCLIParser):
    def __init__(self):
        super().__init__(description="Argument Parser for the training script.")
        # Add training specific arguments here
        # e.g. self.add_argument('--agent_mode', type=str, choices=AVAILABLE_AGENTS, required=False, help='Mode of the agent.')
        # Add other training specific arguments as needed
        # model specific arguments

        # hyperparameters
        self.add_argument("--batch_size", type=int, default=128,
                          help="Batch size for training.")
        self.add_argument("--policy_lr", type=float, default=0.001,
                          help="Learning rate for the policy optimizer.")
        self.add_argument("--critic_lr", type=float, default=0.001,
                          help="Learning rate for the critic optimizer.")
        self.add_argument("--tau", type=float, default=0.005,
                          help="Polyak averaging factor for target network updates.")
        self.add_argument("--gamma", type=float, default=0.975,
                          help="Discount factor for future rewards.")

        self.add_argument("--warmup_steps", type=int, default=5000,
                          help="Number of warmup steps before training starts.")

        self.add_argument("--timesteps", type=int, default=int(4e6),
                          help="Total number of training timesteps.")

        self.add_argument("--train_frequency", type=int,
                          default=1, help="Frequency of training steps.")

        self.add_argument("--update_frequency", type=int, default=300,
                          help="Frequency of target network updates.")

        self.add_argument("--checkpoint_frequency", type=int, default=50000,
                          help="Frequency (in steps) to save model checkpoints.")

        self.add_argument("--action_repeats", type=int, default=2,
                          help="Number of times to repeat each action in the environment.")

        # agent training arguments
        self.add_argument("--agent_mode", type=str, default="TD3",
                          required=False, help="Mode of the agent. (filename without .py)")

        # path to saved models
        # self.add_argument("--load_model_path", type=str,
        #                   default=None, help="Path to load trained models from.")

        # self.add_argument("--train_from_checkpoint", action="store_true", default=False,
        #                   help="Flag to indicate whether to train from a checkpoint.")

        self.add_argument("--eval_frequency", type=int, default=5000,
                          help="Frequency (in steps) to evaluate the agent during training.")

        self.add_argument("--exploration_noise", type=float, default=0.1,
                          help="Standard deviation of Gaussian exploration noise.")
        
        self.add_argument("--policy_noise", type=float, default=0.2,
                          help="Standard deviation of noise added to actions from target policy.")
        
        self.add_argument("--noise_clip", type=float, default=0.5,
                          help="Maximum noise value added to actions to actions from target policy.")

        self.add_argument("--adaptive_weights_actor", action="store_true", default=False,
                          help="Bool to enable adaptive weights for actor updates for A-TD3.")
        self.add_argument("--smoothing_coeff_beta_actor", type=float, default=0.99,
                          help="Smoothing coefficient of exponentially weighted average for actor updates in A-TD3.")
        self.add_argument("--actor_weight_xi1", type=float, default=0.5,
                          help="Truncation factor (min) for actor updates in A-TD3.")
        self.add_argument("--actor_weight_xi2", type=float, default=1.5,
                          help="Truncation factor (max) for actor updates in A-TD3.")
        self.add_argument("--adaptive_weights_critic", action="store_true", default=False,
                          help="Bool to enable adaptive weights for critic updates for A-TD3.")
        self.add_argument("--smoothing_coeff_beta_critic", type=float, default=0.99,
                          help="Smoothing coefficient of exponentially weighted average for critic updates in A-TD3.")
        self.add_argument("--critic_weight_eta1", type=float, default=0.5,
                          help="Truncation factor (min) for critic updates in A-TD3.")
        self.add_argument("--critic_weight_eta2", type=float, default=1.5,
                          help="Truncation factor (max) for critic updates in A-TD3.")
         
        # replay buffer arguments
        self.add_argument(
            "--replay_buffer",
            type=str,
            choices=AVAILABLE_REPLAY_BUFFERS,
            required=False,
            default="STANDARD",
            help="Type of replay buffer to use.",
        )

        self.add_argument("--buffer_size", type=int,
                          default=1000000, help="Replay buffer size.")
        
        self.add_argument("--alpha", type=float,
                          default=0.6, help="Alpha value for per buffer indicating how much priority is used.")
        
        self.add_argument("--seq_length", type=int,
                          default=1, help="Sequence length sampled from per buffer.")
        
        # self.add_argument("--bc_pretrain_steps", type=int,
        #                   default=1000000, help="Training steps for Behavior Cloning pre-training.")

        # optimizer arguments
        # TODO: integrate optuna optimization
        self.add_argument("--optimize", action="store_true", default=False,
                          help="Flag to enable Optuna optimization during training.")
        self.add_argument("--n_trials", type=int, default=50,
                          help="Number of trials for Optuna optimization.")

    def parse_to_dataclass(self) -> TrainingConfig:
        args = vars(self.parse_args())

        if "agent_mode" not in args or args["agent_mode"] is None:
            raise ValueError(
                "The 'agent_mode' argument is required for training.")

        agent_mode = args.pop("agent_mode")

        if agent_mode not in AVAILABLE_AGENTS:
            logging.error(
                f"Agent mode '{agent_mode}' is not recognized. Available modes: {list(AVAILABLE_AGENTS)}")
            raise ValueError(
                f"Agent mode '{agent_mode}' is not recognized. Available modes: {list(AVAILABLE_AGENTS)}")

        if agent_mode == "SAC":
            agent_config = SACAgentConfig(
                agent_mode=agent_mode,
                agent_filename=args["agent_filename"],
                policy_lr=args.pop("policy_lr"),
                critic_lr=args.pop("critic_lr"),
                gamma=args.pop("gamma"),
                tau=args.pop("tau"),
                train_from_checkpoint=args.pop("train_from_checkpoint"),
                load_model_path=args.pop("load_model_path"),
                eval_frequency=args.pop("eval_frequency"),
            )
        elif agent_mode == "TD3":
            agent_config = TD3AgentConfig(
                agent_mode=agent_mode,
                agent_filename=args["agent_filename"],
                policy_lr=args.pop("policy_lr"),
                critic_lr=args.pop("critic_lr"),
                gamma=args.pop("gamma"),
                tau=args.pop("tau"),
                eval_frequency=args.pop("eval_frequency"),
            )
        elif agent_mode == "A_TD3":
            agent_config = A_TD3AgentConfig(
                agent_mode=agent_mode,
                agent_filename=args["agent_filename"],
                policy_lr=args.pop("policy_lr"),
                critic_lr=args.pop("critic_lr"),
                gamma=args.pop("gamma"),
                tau=args.pop("tau"),
                eval_frequency=args.pop("eval_frequency"),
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
            )
        else:
            agent_config = AgentConfig(agent_mode=args.pop(
                "agent_mode"), agent_filename=args["agent_filename"])
        replay_buffer_config = ReplayBufferConfig(
            buffer_name=args.pop("replay_buffer"),
            buffer_size=args.pop("buffer_size"),
            kwargs={}
        )

        unused_keys = set(args.keys() - {f.name for f in fields(TrainingConfig)})
        for key in unused_keys:
            logging.warning(f"Argument '{key}' is not used in TrainingConfig and will be ignored.")
            args.pop(key)
            
        return TrainingConfig(agent=agent_config, replay_buffer=replay_buffer_config, **args)


class EvalCLIParser(BaseCLIParser):
    def __init__(self):
        super().__init__(description="Argument Parser for the evaluation script.")
        # Add evaluation specific arguments here
        self.add_argument("--run_path", type=str, default="53h32nuu", required=False,
                          help="Run path (copied from W&B) to load the trained agent.")

        self.add_argument("--download_dir", type=str, default="./downloaded_models",
                          help="Directory to download the model artifacts.")

        self.add_argument("--tag", type=str, default="best",
                          help="Tag of the artifact to download.")

    def parse_to_dataclass(self) -> EvalConfig:
        known_args, unknown_args = self.parse_known_args()

        if unknown_args:
            logging.warning(f"Unknown arguments are ignored in the eval parser: {unknown_args}")
        args = vars(known_args)
        return EvalConfig(**args)


class CompetitionCLIParser(ArgumentParser):
    def __init__(self):
        super().__init__(description="Argument Parser for the competition script.")
        self.add_argument("--path_downloaded_models_dir", type=str, default=COMPETITION_DIR,
                          help="Path to the directory containing downloaded models.")
        self.add_argument("--model_filename", type=str, default="TD3",
                          help="Model file name to use for the competition.")
