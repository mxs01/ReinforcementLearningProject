"""
@fileoverview: Custom Argument Parser for Training and Evaluation to ensure DRY principles.
"""

from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
import logging
from utils.constants import AVAILABLE_AGENTS, AVAILABLE_LOG_LEVELS, AVAILABLE_REPLAY_BUFFERS, OPPONENTS_MODEL_DIR
from configs import ReplayBufferConfig, TrainingConfig, EvalConfig, LeagueTrainingConfig, create_agent_config
from utils.constants import DOWNLOADED_MODELS_DIR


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

        # hyperparameters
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
        self.add_argument("--target_entropy", type=float, default=None, help="Target entropy for auto alpha. Defaults to -action_dim (standard SAC heuristic).")
        self.add_argument("--log_lower_bound", type=float, default=-5.0, help="Lower bound for log standard deviation.")
        self.add_argument("--log_upper_bound", type=float, default=2.0, help="Upper bound for log standard deviation.")

        self.add_argument("--lr_warmup_steps", type=int, default=1000, help="Number of linear warmup steps for learning rate schedulers (0 to disable).")

        self.add_argument("--warmup_steps", type=int, default=5000, help="Number of warmup steps before training starts.")

        self.add_argument("--timesteps", type=int, default=int(1e6), help="Total number of training timesteps.")

        self.add_argument("--train_frequency", type=int, default=1, help="Frequency of training steps.")

        self.add_argument("--update_frequency", type=int, default=300, help="Frequency of target network updates.")

        self.add_argument("--checkpoint_frequency", type=int, default=500, help="Frequency (in steps) to save model checkpoints.")

        self.add_argument("--action_repeats", type=int, default=2, help="Number of times to repeat each action in the environment.")

        # agent training arguments
        self.add_argument("--agent_mode", type=str, default="TD3", required=False, help="Mode of the agent. (filename without .py)")

        self.add_argument("--hidden_sizes", type=int, nargs="+", default=None, help="Hidden layer sizes for actor/critic networks. E.g. --hidden_sizes 256 256")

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

        # reward normalization / scaling
        self.add_argument("--no_normalize_rewards", action="store_true", default=False, help="Disable reward scaling entirely (raw rewards used as-is).")
        self.add_argument("--reward_scale", type=float, default=10.0, help="Fixed divisor for reward scaling. Hockey rewards are in [-10, 10], so 10.0 normalizes to [-1, 1].")

        # observation normalization (disabled by default; LayerNorm handles this)
        self.add_argument("--normalize_observations", action="store_true", default=False, help="Enable RunningMeanStd observation normalization. Disabled by default since LayerNorm in actor/critic handles input normalization without non-stationarity.")

        # optimizer arguments
        # TODO: integrate optuna optimization
        self.add_argument("--optimize", action="store_true", default=False, help="Flag to enable Optuna optimization during training.")
        self.add_argument("--n_trials", type=int, default=50, help="Number of trials for Optuna optimization.")

    def parse_to_dataclass(self) -> TrainingConfig:
        args = vars(self.parse_args())

        if "agent_mode" not in args or args["agent_mode"] is None:
            raise ValueError("The 'agent_mode' argument is required for training.")

        agent_mode = args.pop("agent_mode")

        agent_config = create_agent_config(agent_mode, args)

        replay_buffer_config = ReplayBufferConfig(
            buffer_name=args.pop("replay_buffer"),
            buffer_size=args.pop("buffer_size"),
        )

        return TrainingConfig(agent=agent_config, replay_buffer=replay_buffer_config, **args)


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
        self.add_argument("--eval_episodes", type=int, default=50, help="Number of episodes per baseline for evaluation.")
        self.add_argument("--eval_frequency", type=int, default=10000, help="Frequency (in steps) to run baseline evaluation.")

        # Training intensity
        self.add_argument("--utd_ratio", type=int, default=1, help="Update-to-data ratio: number of gradient updates per env step. Default 1 (1:1 updates). Higher = more sample-efficient but risks overfitting on non-stationary data.")

        # League toggles
        self.add_argument("--enable_main_exploiter", action="store_true", default=False, help="Enable the main exploiter (disabled by default).")
        self.add_argument("--enable_league_exploiter", action="store_true", default=False, help="Enable the league exploiter (disabled by default).")
        self.add_argument("--enable_exploiters", action="store_true", default=False, help="Enable both exploiters (main and league).")
        self.add_argument("--disable_snapshots", action="store_true", default=False, help="Disable main agent snapshots.")

    def parse_to_dataclass(self) -> LeagueTrainingConfig:
        args = vars(self.parse_args())
        if "agent_mode" not in args or args["agent_mode"] is None:
            raise ValueError("The 'agent_mode' argument is required for training.")

        # Handle enable_exploiters shortcut
        if args.get("enable_exploiters"):
            args["enable_main_exploiter"] = True
            args["enable_league_exploiter"] = True
        # Remove the shortcut flag as it's not in the dataclass
        args.pop("enable_exploiters", None)

        agent_mode = args.pop("agent_mode")

        if agent_mode not in AVAILABLE_AGENTS:
            logging.error(f"Agent mode '{agent_mode}' is not recognized. Available modes: {list(AVAILABLE_AGENTS)}")
            raise ValueError(f"Agent mode '{agent_mode}' is not recognized. Available modes: {list(AVAILABLE_AGENTS)}")

        agent_config = create_agent_config(agent_mode, args)

        replay_buffer_config = ReplayBufferConfig(
            buffer_name=args.pop("replay_buffer"),
            buffer_size=args.pop("buffer_size"),
        )

        return LeagueTrainingConfig(agent=agent_config, replay_buffer=replay_buffer_config, **args)