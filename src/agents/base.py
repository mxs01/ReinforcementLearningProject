"""
        @fileoverview Abstract class with clear interface to ensure easy swaps in the training logic.
"""
from abc import ABC, abstractmethod
import numpy as np
import logging
import tempfile
import wandb
import os
import torch


class AbstractAgent(ABC):

    def save_checkpoint(self, artifact_name: str, step: int, optimizer: torch.optim.Optimizer) -> None:
        """Log the trained model as an artifact in W&B

        Args:
                agent (nn.Module): RL Model
                artifact_name (str): Name of the model artifact
        """
        try:
            logging.info(f"Save the checkpoint at step {step}...")
            with tempfile.TemporaryDirectory() as tmpdir:
                model_name = f"{artifact_name}.pth"
                out_file = os.path.join(tmpdir, model_name)

                checkpoint = {
                    'step': step,
                    'model_state_dict': self.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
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
    def select_action(self, state: np.ndarray):
        """Select an action based on the current state.

        Args:
            state (np.ndarray): The current state of the environment.

        Returns:
            np.ndarray: The action to be taken.
        """
        pass

    @abstractmethod
    def train(self, replay_buffer):
        """Train the agent using experiences from the replay buffer.

        Args:
            replay_buffer (AbstractReplayBuffer): The replay buffer containing experiences.
        """
        pass
