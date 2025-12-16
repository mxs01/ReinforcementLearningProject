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
import numpy as np
import torch
from hockey.hockey_env import BasicOpponent, HumanOpponent
from utils.custom_parser import OpponentConfig

import wandb


class AbstractAgent(ABC):
    def __init__(self, agent_config: dataclass, opponent_config: dataclass, model: torch.nn, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        super().__init__()
        self.model = model(state_dim, action_dim)
        self.agent_config = agent_config

        self._train_env = train_env
        self._eval_env = eval_env

        self.device = torch.device("cpu")
        self._eval_win_ratio = -1.0

        self.dynamically_load_opponent(opponent_config)

    def load_state_dict(self, state_dict: dict) -> None:
        """Load model state dict.

        Args:
            state_dict (dict): Model state dictionary.
        """
        self.model.load_state_dict(state_dict)
        logging.info("Model state dict loaded successfully.")

    def get_state_dict(self) -> dict:
        """Get model state dict.

        Returns:
            dict: Model state dictionary.
        """
        return self.model.state_dict()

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

    def dynamically_load_opponent(self, op_cfg: OpponentConfig) -> None:
        """Dynamically load an opponent agent based on the provided name.

        Args:
            op_cfg (OpponentConfig): Configuration for the opponent agent.
        """
        logging.info(f"Loading opponent agent: {op_cfg.opponent_name}")
        if op_cfg.opponent_name == "basic":
            self.opponent = BasicOpponent(weak=op_cfg.weak_opponent)
        elif op_cfg.opponent_name == "human":
            self.opponent = HumanOpponent(env=self._train_env, player=op_cfg.player)
        else:
            raise ValueError(f"Opponent '{op_cfg.opponent_name}' is not recognized.")

    def train(self, samples_batched: np.ndarray, step: int) -> float:
        """Wrapper to ensure consistent W&B logging

        Args:
            samples_batched (np.ndarray): Sampled batch of experiences.
            step (int): current step in training loop

        Returns:
            float: loss value
        """

        states = samples_batched[:,0]
        actions = samples_batched[:,1]
        rewards = samples_batched[:,2]
        next_states = samples_batched[:,3]
        dones = samples_batched[:,4]
        
        states = torch.tensor(np.vstack(states), dtype=torch.float32).to(self.device)
        actions = torch.tensor(np.vstack(actions), dtype=torch.float32).to(self.device)
        rewards = torch.tensor(np.vstack(rewards), dtype=torch.float32).to(self.device)
        next_states = torch.tensor(np.vstack(next_states), dtype=torch.float32).to(self.device)
        dones = torch.tensor(np.vstack(dones), dtype=torch.float32).to(self.device)
        
        
        training_metrics = self._train(states=states, actions=actions, rewards=rewards, next_states=next_states, dones=dones)

        if "loss" not in training_metrics:
            raise KeyError("Training metrics must include 'loss' key for logging.")

        # log metrics to W&B with train prefix.
        metrics = {f"train/{key}": value for key, value in training_metrics.items()}

        metrics["step"] = step

        print("METRICS:", metrics)

        wandb.log(metrics)
        return training_metrics["loss"].item()

    def eval(self, step: int, seeds: list[int]) -> tuple[float, float]:
        """Evaluate the model for step k.

        Args:
            step (int): current step in training loop
            seeds (list[int]): list of seeds for evaluation episodes

        Returns:
            tuple[float, float]: avg reward, win_ratio
        """

        episode_rewards = []
        episode_wins = []

        self.set_model_to_eval()

        with torch.no_grad():
            for episode, seed in enumerate(seeds):
                total_episode_reward = 0.0
                state, _ = self._eval_env.reset(seed=seed)

                while True:
                    action = self.select_action(state)
                    # opponent needs to act based on its own observation otherwise both agents will play on the same goal
                    state_opp = self._eval_env.obs_agent_two()
                    op_action = self.opponent.act(state_opp)
                    # swapped the actions here for right player
                    next_state, reward, terminated, truncated, info = self._eval_env.step(np.hstack((action, op_action)))

                    done = terminated or truncated

                    state = next_state

                    # add the reward to the current episode reward
                    total_episode_reward += reward
                    if done:
                        # check for win
                        # Winner logic
                        # -1 = loss, 0 = draw, 1 = win
                        winner = info.get("winner", -1)

                        episode_rewards.append(total_episode_reward)
                        episode_wins.append(winner)
                        break

                logging.info(
                    f"Evaluation Episode {episode + 1:>8}: Started: {self._eval_env.one_starts} | Wins: {episode_wins.count(1):>7}/{len(episode_wins):>7} | Draws: {episode_wins.count(0):>7}/{len(episode_wins):>7} | Losses: {episode_wins.count(-1):>7}/{len(episode_wins):>7}"
                )
        episode_rewards = np.array(episode_rewards, np.float32)
        episode_wins = np.array(episode_wins, np.int8)

        avg_reward = np.mean(episode_rewards)
        median_reward = np.median(episode_rewards)
        win_ratio = np.sum(episode_wins == 1.0) / len(episode_wins)
        losses_ratio = np.sum(episode_wins == -1.0) / len(episode_wins)
        draw_ratio = np.sum(episode_wins == 0.0) / len(episode_wins)

        wandb.log(
            {
                "eval/reward": wandb.Histogram(episode_rewards),
                "eval/avg_reward": avg_reward,
                "eval/median_reward": median_reward,
                "eval/win_ratio": win_ratio,
                "eval/draw_ratio": draw_ratio,
                "eval/losses_ratio": losses_ratio,
                "step": step,
            }
        )

        logging.info("########################################################################")
        logging.info("Performance over Evaluation Episodes:")
        logging.info(f"Average Reward: {avg_reward::>10.2f}")
        logging.info(f"Median Reward: {median_reward::>10.2f}")
        logging.info(f"Win Ratio: {win_ratio:>10.2f}")
        logging.info(f"Draw Ratio: {draw_ratio::>10.2f}")
        logging.info(f"Losses Ratio: {losses_ratio::>10.2f}")

        return avg_reward, win_ratio

    def save_checkpoint(self, artifact_name: str, step: int, optimizer: torch.optim.Optimizer, seeds: list[int]) -> None:
        """Save model and optimizer states as a W&B artifact.

        Args:
            artifact_name (str): Name of the model artifact.
            step (int): Training step number associated with checkpoint.
            optimizer (torch.optim.Optimizer): Optimizer instance.
            seeds (list[int]): list of seeds for evaluation episodes
        """
        try:
            logging.info(f"Evaluating model for checkpoint at step {step}...")

            avg_eval_reward, avg_eval_win_ratio = self.eval(step=step, seeds=seeds)

            if avg_eval_win_ratio > self._eval_win_ratio:
                self._eval_win_ratio = avg_eval_win_ratio
                logging.info(f"Saving checkpoint at step {step}...")
                with tempfile.TemporaryDirectory() as tmpdir:
                    model_name = f"{artifact_name}.pth"
                    out_file = os.path.join(tmpdir, model_name)

                    checkpoint = {
                        "step": step,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "agent_config": self.agent_config,
                    }

                    torch.save(checkpoint, out_file)

                    artifact = wandb.Artifact(
                        name=artifact_name,
                        type="model",
                        description="Trained RL Agent Model",
                        metadata={"step": step, "val_reward": avg_eval_reward, "win_ratio": avg_eval_win_ratio},
                    )
                    artifact.add_file(out_file, name=model_name)
                    wandb.log_artifact(artifact, aliases=["latest", "best"])

        except Exception as e:
            logging.error(f"Failed to save checkpoint for step {step}: {e}")

        finally:
            logging.info("Checkpoint process completed.")
            self.set_model_to_train()

    @abstractmethod
    def select_action(self, state: np.ndarray) -> np.ndarray:
        """Select an action based on the current state.

        Args:
            state (np.ndarray): Current environment state.

        Returns:
            np.ndarray: Action chosen by the agent.
        """
        raise NotImplementedError("select_action method must be implemented in subclasses.")

    @abstractmethod
    def _train(self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor) -> dict:
        """Train the agent using experiences from the replay buffer.

        Args:
            states (torch.Tensor): Batch of states.
            actions (torch.Tensor): Batch of actions.
            rewards (torch.Tensor): Batch of rewards.
            next_states (torch.Tensor): Batch of next states.
            dones (torch.Tensor): Batch of done flags.
        Returns:
            dict: training metrics to log to W&B.
        """
        raise NotImplementedError("train method must be implemented in subclasses.")
