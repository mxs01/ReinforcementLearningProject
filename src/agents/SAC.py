"""
@fileoverview: This module contains the training logic and the arguments parser for the training script.
"""

from dataclasses import dataclass

import numpy as np
import torch
from replay_buffer.base import AbstractReplayBuffer
import gymnasium as gym
from agents.base import AbstractAgent


class SACNetwork(torch.nn.Module):
    def __init__(self, state_dim: tuple, action_dim: tuple):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Define the forward pass
        raise NotImplementedError("Forward pass not implemented yet.")


class SACAgent(AbstractAgent):
    def __init__(self, agent_config: dataclass, opponent_config: dataclass, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Constructor for an SAC Agent

        Args:
            agent_config (dataclass): configuration of the agent itself
            opponent_config (dataclass): configuration for the opponent agent
            state_dim (tuple): the state dimensions
            action_dim (tuple): the action dimension
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
        """
        super().__init__(model=SACNetwork,
                         state_dim=state_dim,
                         action_dim=action_dim,
                         agent_config=agent_config,
                         opponent_config=opponent_config,
                         train_env=train_env,
                         eval_env=eval_env
                         )

    def select_action(self, state: np.ndarray) -> np.ndarray:
        pass

    def _train(self, replay_buffer: AbstractReplayBuffer) -> None:
        pass
