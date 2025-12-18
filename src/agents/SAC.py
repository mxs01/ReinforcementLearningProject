"""
@author: Max Schnitt
@fileoverview: This module contains the training logic and the arguments parser for the training script.
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.base import AbstractActorCriticAgent
from configs import SACAgentConfig, OpponentConfig


class ActorNetwork(nn.Module):
    def __init__(self, state_dim: np.ndarray, action_dim: np.ndarray) -> None:
        """Implementation of a Actor Network as descibed in Soft Actor-Critic Algorithms and Applications (Haarnoja et al 2019)

        Args:
            action_dim (np.ndarray): Continuous action dimension of the environment

        """
        super(ActorNetwork, self).__init__()
        self.action_dim = action_dim

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(
                in_channels=state_dim[0], out_channels=32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64,
                      kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64,
                      kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        self.mlp = nn.Sequential(
            nn.Linear(7*7*64, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
        )

        self.mu_head = nn.Linear(128, action_dim[0])
        self.log_std_head = nn.Linear(128, action_dim[0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass which returns mu and sigma that describe the stochastic policy.

        Args:
            x (torch.Tensor): _description_

        Returns:
            torch.Tensor: _description_
        """

        feature_map = self.feature_extractor(x)
        latent_features = self.mlp(feature_map)
        # extract mu and sigma from output
        mu = self.mu_head(latent_features)
        log_std = self.log_std_head(latent_features)
        return mu, log_std


class SoftQNetwork(torch.nn.Module):
    def __init__(self, state_dim: np.ndarray, action_dim: np.ndarray) -> None:
        """Implementation of a SoftQNetwork used as a Critic in SAC v2

        Raises:
            NotImplementedError: _description_
        """
        super(SoftQNetwork, self).__init__()
        # Placeholder for actual network layers
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(
                in_channels=state_dim[0], out_channels=32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64,
                      kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64,
                      kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        self.mlp = nn.Sequential(
            nn.Linear(7*7*64 + action_dim[0], 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass of soft q network

        Args:
            state (torch.Tensor): current state
            action (torch.Tensor): selected action

        Returns:
            torch.Tensor: Q-values
        """

        feature_map = self.feature_extractor(state)
        feature_map = torch.cat([feature_map, action], dim=-1)
        out = self.mlp(feature_map)
        return out


class SACAgent(AbstractActorCriticAgent):
    def __init__(self, agent_config: SACAgentConfig, opponent_config: OpponentConfig, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Constructor for an SAC Agent

        Args:
            agent_config (SACAgentConfig): configuration of the agent itself
            opponent_config (OpponentConfig): configuration for the opponent agent
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
        """
        super().__init__(agent_config=agent_config,
                         opponent_config=opponent_config,
                         state_dim=state_dim,
                         action_dim=action_dim,
                         train_env=train_env,
                         eval_env=eval_env)

        # fill the registry with the networks and their optimizers
        self._register_component(
            "policy", ActorNetwork, action_dim, state_dim, agent_config.policy_lr)
        self._register_component(
            "soft_qnet_1", SoftQNetwork, action_dim, state_dim, agent_config.critic_lr)
        self._register_component(
            "soft_qnet_2", SoftQNetwork, action_dim, state_dim, agent_config.critic_lr)
        self._register_component(
            "target_qnet_1", SoftQNetwork, action_dim, state_dim)
        self._register_component(
            "target_qnet_2", SoftQNetwork, action_dim, state_dim)

    def _compute_mu_sigma(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mu and sigma for a given state (used during evaluation)

        Args:
            state (torch.Tensor): current state

        Returns:
            tuple[torch.Tensor, torch.Tensor]: mu and sigma
        """
        mu, log_std = self.networks["policy"](state)
        log_std = torch.clamp(
            log_std, min=self.agent_config.log_lower_bound, max=self.agent_config.log_upper_bound)
        sigma = log_std.exp()
        return mu, sigma

    def _select_action_train(self, state: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Sampler to be called during training (reparametrization for gradient flow)

        Args:
            state (np.ndarray): current state

        Returns:
            tuple[torch.Tensor, torch.Tensor]: action and its log probability
        """
        mu, sigma = self._compute_mu_sigma(state=state)

        # reparametrization trick
        dist = torch.distributions.Normal(mu, sigma)
        z = dist.rsample()
        # squash the action to be in the range [-1, 1] as described in the SAC paper.
        action = torch.tanh(z)

        log_prob = dist.log_prob(z)
        # F.relu to ensure that log is not log(0) due to numerical instability.
        log_prob -= torch.log(F.relu(1 - action.pow(2)) +
                              self.agent_config.epsilon)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob

    def _select_action_eval(self, state: np.ndarray) -> np.ndarray:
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

    def _soft_policy_evaluation(self, next_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the next actions and their log probabilities for a batch of next states

        Args:
            next_states (torch.Tensor): batch of next states

        Returns:
            tuple[torch.Tensor, torch.Tensor]: next actions and their log probabilities
        """
        with torch.no_grad():
            next_actions, log_prob_next_actions = self._sample_action(
                next_states)
        return next_actions, log_prob_next_actions

    def _compute_target_q_values(self, next_states: torch.Tensor, next_actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute target Q-values from the target networks

        Args:
            next_states (torch.Tensor): batch of next states
            next_actions (torch.Tensor): batch of next actions

        Returns:
            tuple[torch.Tensor, torch.Tensor]: target_q1_values, target_q2_values
        """
        with torch.no_grad():
            target_q1_values = self.networks["target_qnet_1"](
                next_states, next_actions)
            target_q2_values = self.networks["target_qnet_2"](
                next_states, next_actions)
        return target_q1_values, target_q2_values

    def _update_policy_network(self, states: torch.Tensor) -> torch.Tensor:
        """Policy network update step

        Args:
            states (torch.Tensor): batch of current states

        Returns:
            torch.Tensor: policy network loss
        """
        action, log_prob_action = self._sample_action(states)

        q_min = torch.min(self.networks["soft_qnet_1"](
            states, action), self.networks["soft_qnet_2"](states, action))

        loss = (self.agent_config.alpha * log_prob_action - q_min).mean()

        self.optimizers["policy"].zero_grad()
        loss.backward()
        self.optimizers["policy"].step()
        return loss

    def _update_critic_networks(self, states: torch.Tensor, actions: torch.Tensor, soft_bellmann_target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the two critic networks

        Args:
            states (torch.Tensor): batch of current states
            actions (torch.Tensor): batch of current actions
            soft_bellmann_target (torch.Tensor): batch of soft bellmann targets

        Returns:
            tuple[torch.Tensor, torch.Tensor]: losses of the two critic networks
        """
        # compute current q values
        q_1_pred = self.networks["soft_qnet_1"](states, actions)
        q_2_pred = self.networks["soft_qnet_2"](states, actions)

        # compute the losses of the critic networks
        loss_q1 = F.mse_loss(q_1_pred, soft_bellmann_target)
        loss_q2 = F.mse_loss(q_2_pred, soft_bellmann_target)

        # optimize soft q network 1
        self.optimizers["soft_qnet_1"].zero_grad()
        loss_q1.backward()
        self.optimizers["soft_qnet_1"].step()

        # optimize soft q network 2
        self.optimizers["soft_qnet_2"].zero_grad()
        loss_q2.backward()
        self.optimizers["soft_qnet_2"].step()

        return loss_q1, loss_q2

    def _train(self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor) -> dict:
        """Training loop of the SAC v2 Network

        Args:
            states (torch.Tensor): batch of states
            actions (torch.Tensor): batch of actions
            rewards (torch.Tensor): batch of rewards
            next_states (torch.Tensor): batch of next states
            dones (torch.Tensor): batch of done flags
        Returns:
            dict: training metrics to log to W&B
        """
        # compute next actions and log probabilities
        next_actions, log_prob_next_actions = self._soft_policy_evaluation(
            next_states)

        # compute target q values for next states and next_actions
        target_q1_values, target_q2_values = self._compute_target_q_values(
            next_states, next_actions)

        # find the minimum of the two target q values
        q_target = torch.min(target_q1_values, target_q2_values)

        # compute the soft bellmann target
        soft_bellmann_target = self._compute_soft_bellmann_target(
            rewards, dones, q_target, log_prob_next_actions)

        # update the critic networks
        loss_q1, loss_q2 = self._update_critic_networks(
            states, actions, soft_bellmann_target)

        # update the policy network
        loss_p = self._update_policy_network(states)

        # optimize the policy network

        # TODO: automatic update the alpha value

        # update the target networks
        self._update_target_networks()

        return {
            "loss_q1": loss_q1.item(),
            "loss_q2": loss_q2.item(),
            "loss_policy": loss_p.item(),
        }
