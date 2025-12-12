"""
@fileoverview
Abstract class with clear interface to ensure easy swaps in the training logic.
"""

import logging
import os
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
import gymnasium as gym
from hockey import hockey_env
import numpy as np
import torch
from replay_buffer.base import AbstractReplayBuffer
from utils.constants import EVALUATION_SEEDS, AVAILABLE_OPPONENTS
from utils.custom_parser import OpponentConfig
import wandb


class AbstractAgent(ABC):
    def __init__(self, model: torch.nn, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env, config: dataclass) -> None:
        super().__init__()
        self.model = model(state_dim, action_dim)
        self.config = config

        self._train_env = train_env
        self._eval_env = eval_env

        self.device = torch.device("cpu")
        self._val_best_ratio = -float("Inf")

    def set_train_env(self, env: gym.Env) -> None:
        """Set the training environment for the agent.

        Args:
            env (gym.Env): Training environment instance.
        """
        self._train_env = env

    def get_train_env(self) -> gym.Env:
        """Get the training environment.

        Returns:
            gym.Env: Training environment instance.
        """
        return self._train_env

    def set_eval_env(self, env: object) -> None:
        """Set the evaluation environment for the agent.

        Args:
            env (object): Evaluation environment instance.
        """
        self._eval_env = env

    def get_eval_env(self) -> gym.Env:
        """Get the evaluation environment.

        Returns:
            gym.Env: Evaluation environment instance.
        """
        return self._eval_env

    def get_parameters(self) -> dict:
        """Get model parameters.

        Returns:
            dict: Model parameters.
        """
        return (p for p in self.model.parameters() if p.requires_grad)

    def to(self, device: torch.device) -> None:
        """Move the model to the specified device.

        Args:
            device (torch.device): Target device (CPU or GPU).
        """
        logging.info(f"Moving model to device: {device}")
        self.device = device
        self.model.to(device)
        logging.info("Model moved to device.")

    def set_model_to_eval(self) -> None:
        """Set model settings to evaluation mode."""
        logging.info("Setting model to evaluation mode.")
        self.model.eval()
        logging.info("Model set to evaluation mode.")

    def set_model_to_train(self) -> None:
        """Set model settings to training mode."""
        logging.info("Setting model to training mode.")
        self.model.train()
        logging.info("Model set to training mode.")

    def save_checkpoint(self, artifact_name: str, step: int, optimizer: torch.optim.Optimizer) -> None:
        """Save model and optimizer states as a W&B artifact.

        Args:
            artifact_name (str): Name of the model artifact.
            step (int): Training step number associated with checkpoint.
            optimizer (torch.optim.Optimizer): Optimizer instance.
        """
        try:

            logging.info(f"Evaluating model for checkpoint at step {step}...")

            val_loss, val_reward, win_ratio = self.eval()

            if win_ratio > self._val_best_ratio:
                self._val_best_ratio = win_ratio
                logging.info(f"Saving checkpoint at step {step}...")
                with tempfile.TemporaryDirectory() as tmpdir:
                    model_name = f"{artifact_name}.pth"
                    out_file = os.path.join(tmpdir, model_name)

                    checkpoint = {
                        "step": step,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    }

                    torch.save(checkpoint, out_file)

                    artifact = wandb.Artifact(
                        name=artifact_name,
                        type="model",
                        description="Trained RL Agent Model",
                        metadata={"step": step,
                                  "val_reward": val_reward,
                                  "val_loss": val_loss
                                  }
                    )
                    artifact.add_file(out_file, name=model_name)
                    wandb.log_artifact(artifact, aliases=["latest", "best"])

        except Exception as e:
            logging.error(f"Failed to save checkpoint for step {step}: {e}")

    @abstractmethod
    def select_action(self, state: np.ndarray) -> np.ndarray:
        """Select an action based on the current state.

        Args:
            state (np.ndarray): Current environment state.

        Returns:
            np.ndarray: Action chosen by the agent.
        """
        raise NotImplementedError(
            "select_action method must be implemented in subclasses.")

    def dynamically_load_opponent(self, cfg: OpponentConfig) -> None:
        """Dynamically load an opponent agent based on the provided name.

        Args:
            opponent_name (str): Name of the opponent agent to load.
        """
        logging.info(f"Loading opponent agent: {cfg.opponent_name}")
        if cfg.opponent_name == 'basic':
            self.opponent = hockey_env.HockeyEnv_BasicOpponent(
                env=self._train_env, mode=cfg.mode, weak_opponent=cfg.weak_opponent)
        elif cfg.opponent_name == 'human':
            self.opponent = hockey_env.HumanOpponent(
                env=self._train_env,  player=cfg.player)
        else:
            raise ValueError(
                f"Opponent '{cfg.opponent_name}' is not recognized.")

    @abstractmethod
    def train(self, replay_buffer: AbstractReplayBuffer) -> None:
        """Train the agent using experiences from the replay buffer.

        Args:
            replay_buffer (AbstractReplayBuffer): Replay buffer instance.
        """
        raise NotImplementedError(
            "train method must be implemented in subclasses.")

    def _is_left_player(self, eval=False) -> bool:
        """Check if we are playing on the left or on the right side

        Args:
            eval (bool): Whether we are in evaluation mode or training mode.

        Returns:
            bool: True if playing on the left side, False otherwise.
        """
        if eval:
            state, _ = self._eval_env.reset()
        else:
            state, _ = self._train_env.reset()
        return state[0] < 0

    def _eval_player_left(self) -> None:
        """Evaluate the player by playing the right side
        """
        with torch.no_grad():

            for episode, seed in enumerate(EVALUATION_SEEDS):
                total_episode_reward = 0.0
                outcome = False
                state, _ = self._eval_env.reset(seed=seed)

                while True:
                    action_rl_agent = self.select_action(state)
                    action_opponent = self._eval_env.sample_opponent_action()
                    next_state, reward, terminated, truncated, info = self._eval_env.step(
                        action)
                    done = terminated or truncated

                    state = next_state

                    # add the reward to the current episode reward
                    total_episode_reward += reward
                    if done:
                        # check for win
                        # Winner logic
                        # -1 = loss, 0 = draw, 1 = win

                        winner = info.get("winner", -1)
                        if winner == 1:
                            outcome = "Win"
                        elif winner == 0:
                            outcome = "Draw"
                        else:
                            outcome = "Loss"

                        episode_rewards.append(total_episode_reward)
                        episode_wins.append(winner)
                        break

                logging.info(
                    f"Evaluation Episode {episode + 1:>8}: Reward = {total_episode_reward::>10.2f} | Outcome={outcome} | Side={'Left' if is_left_player else 'Right'} | Started: {has_started}")

        episode_rewards = np.array(episode_rewards, np.float32)
        episode_wins = np.array(episode_wins, np.int8)

        avg_reward = np.mean(episode_rewards)
        median_reward = np.median(episode_rewards)
        win_ratio = np.sum(episode_wins == 1.0) / len(episode_wins)
        losses_ratio = np.sum(episode_wins == -1.0) / len(episode_wins)
        draw_ratio = np.sum(episode_wins == 0.0) / len(episode_wins)

        logging.info("Performance over Evaluation Episodes:")
        logging.info(f"Average Reward: {avg_reward::>10.2f}")
        logging.info(f"Median Reward: {median_reward::>10.2f}")
        logging.info(f"Win Ratio: {win_ratio:>10.2f}")
        logging.info(f"Draw Ratio: {draw_ratio::>10.2f}")
        logging.info(f"Losses Ratio: {losses_ratio::>10.2f}")

        return avg_reward, median_reward, win_ratio

    def _eval_player_right(self) -> None:
        pass

    def _eval(self):

    def eval(self) -> None:
        """Evaluate the agent's performance."""

        episode_rewards = []
        episode_wins = []

        self.set_model_to_eval()

        is_left_player = self._is_left_player(eval=True)
        # check if we started on the left side
        has_started = (self._eval_env.one_starts and is_left_player) or (
            not self._eval_env.one_starts and not is_left_player)
