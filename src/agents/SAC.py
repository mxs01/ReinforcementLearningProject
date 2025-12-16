"""
@author: Max Schnitt
@fileoverview: This module contains the training logic and the arguments parser for the training script.
"""

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from agents.base import AbstractAgent
from dataclasses import dataclass

from utils.custom_parser import AgentConfig


@dataclass
class SACAgentConfig(AgentConfig):
    """Configuration dataclass for SAC Agent

    Attributes:
        policy_lr (float): Learning rate for the policy network
        critic_lr (float): Learning rate for the critic networks
        value_lr (float): Learning rate for the value network
        gamma (float): Discount factor for future rewards
        tau (float): Polyak averaging factor for target network updates
        alpha (float): Entropy regularization coefficient
        log_lower_bound (float): Lower bound for log standard deviation
        log_upper_bound (float): Upper bound for log standard deviation
        epsilon (float): Small constant for numerical stability  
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
        """Implementation of a Actor Network as descibed in Soft Actor-Critic Algorithms and Applications (Haarnoja et al 2019)

        Args:
            action_dim (np.ndarray): Continuous action dimension of the environment

        """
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
    def __init__(self) -> None:
        """Implementation of a SoftQNetwork used as a Critic in SAC v2

        Raises:
            NotImplementedError: _description_
        """
        super(SoftQNetwork, self).__init__()

        raise NotImplementedError("SoftQNetwork is not implemented yet.")
        # Placeholder for actual network layers
        self.net = torch.nn.Linear(10, 1)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass of soft q network

        Args:
            state (torch.Tensor): current state
            action (torch.Tensor): selected action

        Returns:
            torch.Tensor: Q-value
        """

        x = torch.cat([state, action], dim=-1)
        q_value = self.net(x)
        return q_value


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

        # initialize target networks
        self._init_soft_q_targets()

    def _init_soft_q_targets(self) -> None:
        """Initialize the target and the q networks with the same weight matrix
        """
        self.target_qnet_1.load_state_dict(self.soft_qnet_1.state_dict())
        self.target_qnet_2.load_state_dict(self.soft_qnet_2.state_dict())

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

    def _sample_action(self, state: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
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
            target_q1_values = self.target_qnet_1(next_states, next_actions)
            target_q2_values = self.target_qnet_2(next_states, next_actions)
        return target_q1_values, target_q2_values

    def _compute_soft_bellmann_target(self, rewards: torch.Tensor, dones: torch.Tensor, min_q_target: torch.Tensor, log_prob_next_actions: torch.Tensor) -> torch.Tensor:
        """Compute the soft bellmann target 

        Args:
            rewards (torch.Tensor): batch of rewards
            dones (torch.Tensor): batch of dones 
            min_q_target (torch.Tensor): batch of min target q values from target networks 1 and 2
            log_prob_next_actions (torch.Tensor): batch of log probabilities of next actions

        Returns:
            torch.Tensor: soft bellmann target
        """
        v_tilde = (min_q_target - self.agent_config.alpha *
                   log_prob_next_actions)
        soft_bellmann_target = (
            rewards + self.agent_config.gamma * (1 - dones) * v_tilde)
        return soft_bellmann_target

    def _update_policy_network(self, states: torch.Tensor) -> torch.Tensor:
        """Policy network update step

        Args:
            states (torch.Tensor): batch of current states

        Returns:
            torch.Tensor: policy network loss
        """
        action, log_prob_action = self._sample_action(states)

        q = torch.min(
            self.soft_qnet_1(states, action),
            self.soft_qnet_2(states, action)
        )

        loss = (self.agent_config.alpha * log_prob_action - q).mean()

        self.policy_optimizer.zero_grad()
        loss.backward()
        self.policy_optimizer.step()
        return loss

    def _update_target_networks(self) -> None:
        """Update the target networks using polyak averaging
        """
        for target_param, param in zip(self.target_qnet_1.parameters(), self.soft_qnet_1.parameters()):
            target_param.data.copy_(
                self.agent_config.tau * param.data +
                (1 - self.agent_config.tau) * target_param.data
            )
        for target_param, param in zip(self.target_qnet_2.parameters(), self.soft_qnet_2.parameters()):
            target_param.data.copy_(
                self.agent_config.tau * param.data +
                (1 - self.agent_config.tau) * target_param.data
            )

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
        q_1_pred = self.soft_qnet_1(states, actions)
        q_2_pred = self.soft_qnet_2(states, actions)

        # compute the losses of the critic networks
        loss_q1 = F.mse_loss(q_1_pred, soft_bellmann_target)
        loss_q2 = F.mse_loss(q_2_pred, soft_bellmann_target)

        # optimize soft q network 1
        self.critic_optimizer_1.zero_grad()
        loss_q1.backward()
        self.critic_optimizer_1.step()

        # optimize soft q network 2
        self.critic_optimizer_2.zero_grad()
        loss_q2.backward()
        self.critic_optimizer_2.step()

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
            rewards, dones, q_target, log_prob_next_actions
        )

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
