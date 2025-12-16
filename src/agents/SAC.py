"""
@fileoverview: This module contains the training logic and the arguments parser for the training script.
"""

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.functional as F
from replay_buffer.base import AbstractReplayBuffer

from agents.base import AbstractAgent
from dataclasses import dataclass

from utils.custom_parser import AgentConfig


class SACAgentConfig(AgentConfig):
    """Specific hyperparameter config for the SAC Agent
    """

    policy_lr: float
    critic_lr: float
    value_lr: float
    gamma: float
    tau: float
    alpha: float
    log_lower_bound: float
    log_upper_bound: float
    epsilon: float = 1e-6


class ActorCriticNetwork(torch.nn.Module):
    def __init__(self, action_dim: np.ndarray) -> None:
        super(ActorCriticNetwork, self).__init__()
        self.action_dim = action_dim

        raise NotImplementedError("ActorCriticNetwork is not implemented yet.")
        # Placeholder for actual network layers
        self.net = torch.nn.Linear(10, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass which returns mu and sigma that describe the stochastic policy.

        Args:
            x (torch.Tensor): _description_

        Returns:
            torch.Tensor: _description_
        """

        out = self.net(x)
        # extract mu and sigma from output
        mu = out[:, 0]
        log_std = out[:, 1]
        return mu, log_std


class SoftQNetwork(torch.nn.Module):
    pass


class SACAgent(AbstractAgent):
    def __init__(self, agent_config: SACAgentConfig, opponent_config: dataclass, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Constructor for an SAC Agent

        Args:
            agent_config (SACAgentConfig): configuration of the agent itself
            opponent_config (dataclass): configuration for the opponent agent
            state_dim (tuple): the state dimensions
            action_dim (tuple): the action dimension
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
        """
        super().__init__(
            model=ActorCriticNetwork, state_dim=state_dim, action_dim=action_dim, agent_config=agent_config, opponent_config=opponent_config, train_env=train_env, eval_env=eval_env
        )

        # setup networks
        self.policy_network = ActorCriticNetwork()

        self.soft_qnet_1 = SoftQNetwork()
        self.soft_qnet_2 = SoftQNetwork()

        self.target_qnet_1 = SoftQNetwork()
        self.target_qnet_2 = SoftQNetwork()

        # setup optimizers
        self.policy_optimizer = torch.optim.Adam(
            self.policy_network.parameters(), lr=agent_config.policy_lr)
        self.critic_optimizer_1 = torch.optim.Adam(
            self.soft_qnet_1.parameters(), lr=agent_config.critic_lr)
        self.critic_optimizer_2 = torch.optim.Adam(
            self.soft_qnet_2.parameters(), lr=agent_config.critic_lr)

    def _compute_mu_sigma(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mu and sigma for a given state (used during evaluation)

        Args:
            state (torch.Tensor): current state

        Returns:
            tuple[torch.Tensor, torch.Tensor]: mu and sigma
        """
        mu, log_std = self.policy_network(state)
        log_std = torch.clamp(
            log_std, min=self.agent_config.log_lower_bound, max=self.agent_config.log_upper_bound)
        sigma = log_std.exp()
        return mu, sigma

    def _sample_action(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sampler to be called during training (reparametrization for gradient flow)

        Args:
            state (np.ndarray): current state

        Returns:
            tuple[np.ndarray, np.ndarray]: action and its log probability
        """

        state_tensor = torch.tensor(state, dtype=torch.float32)
        mu, sigma = self._compute_mu_sigma(state_tensor)

        # reparametrization trick
        dist = torch.distributions.Normal(mu, sigma)
        z = dist.rsample()
        # squash the action to be in the range [-1, 1] as described in the SAC paper.
        action = torch.tanh(z)

        log_prob = dist.log_prob(z)
        log_prob -= torch.log(1 - action.pow(2) + self.agent_config.epsilon)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob

    def select_action(self, state: np.ndarray) -> np.ndarray:
        """Select a stochastic action from the environment. 

        Args:
            state (np.ndarray): current state

        Returns:
            np.ndarray: selected action
        """
        # transform state to tensor and add batch dimension
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            mu, sigma = self._compute_mu_sigma(state_tensor)
            z = mu + sigma * torch.randn_like(sigma)
            action = torch.tanh(z)
        return action.cpu().numpy()[0]

    def _train(self, replay_buffer: AbstractReplayBuffer) -> None:
        pass
