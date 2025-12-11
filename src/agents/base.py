"""
@fileoverview
Abstract class with clear interface to ensure easy swaps in the training logic.
"""

import logging
import os
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
from replay_buffer.base import AbstractReplayBuffer

import wandb


class AbstractAgent(ABC):
    def __init__(self, model: torch.nn, state_dim: tuple, action_dim: tuple, config: dataclass) -> None:
        super().__init__()
        self.model = model(state_dim, action_dim)
        self.config = config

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
                )
                artifact.add_file(out_file, name=model_name)
                wandb.log_artifact(artifact)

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
        raise NotImplementedError("select_action method must be implemented in subclasses.")

    @abstractmethod
    def train(self, replay_buffer: AbstractReplayBuffer) -> None:
        """Train the agent using experiences from the replay buffer.

        Args:
            replay_buffer (AbstractReplayBuffer): Replay buffer instance.
        """
        raise NotImplementedError("train method must be implemented in subclasses.")
