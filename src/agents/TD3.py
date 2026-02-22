"""
@author: Selina Mail
@fileoverview: This module contains the training logic and the arguments parser for the training script with an TD3 agent. Implements the TD3 algorithm as proposed in 'Addressing Function Approximation Error in Actor-Critic Methods' by Fujimoto et al.
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from agents.base import AbstractActorCriticAgent
from typing import Optional

from configs.agents import TD3AgentConfig
from agents.registry import register_rl_agent


class ActorNetwork(nn.Module):
    def __init__(self, state_dim: np.ndarray, action_dim: np.ndarray, hidden_sizes: Optional[list[int]] = None) -> None:
        """Implementation of an Actor Network as descibed in Addressing Function Approximation Error in Actor-Critic Methods (Fujimoto et al., 2018)

        Args:
            state_dim (np.ndarray): State dimension of the environment
            action_dim (np.ndarray): Continuous action dimension of the environment
            hidden_sizes (list[int]): List of hidden layer sizes. Defaults to [400, 300].

        """
        super(ActorNetwork, self).__init__()

        if hidden_sizes is None:
            hidden_sizes = [400, 300]

        layers = []
        prev_size = state_dim[0]
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_size, h))
            layers.append(nn.ReLU())
            prev_size = h
        layers.append(nn.Linear(prev_size, action_dim[0]))
        layers.append(nn.Tanh())

        self.mlp = nn.Sequential(*layers)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            states (torch.Tensor): input states

        Returns:
            torch.Tensor: selected actions
        """
        return self.mlp(states)


class CriticNetwork(torch.nn.Module):
    def __init__(self, state_dim: np.ndarray, action_dim: np.ndarray, hidden_sizes: Optional[list[int]] = None) -> None:
        """Implementation of a Critic Network as descibed in Addressing Function Approximation Error in Actor-Critic Methods (Fujimoto et al., 2018)

        Args:
            state_dim (np.ndarray): State dimension of the environment
            action_dim (np.ndarray): Continuous action dimension of the environment
            hidden_sizes (list[int]): List of hidden layer sizes. Defaults to [400, 300].

        """
        super(CriticNetwork, self).__init__()

        if hidden_sizes is None:
            hidden_sizes = [400, 300]

        layers = []
        prev_size = state_dim[0] + action_dim[0]
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_size, h))
            layers.append(nn.ReLU())
            prev_size = h
        layers.append(nn.Linear(prev_size, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass of q network

        Args:
            state (torch.Tensor): current state
            action (torch.Tensor): selected action

        Returns:
            torch.Tensor: Q-values
        """
        state_action = torch.cat([state, action], dim=-1)
        return self.mlp(state_action)


@register_rl_agent("TD3")
class TD3Agent(AbstractActorCriticAgent):
    def __init__(self, agent_config: TD3AgentConfig, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Constructor for a TD3 Agent

        Args:
            agent_config (TD3AgentConfig): configuration of the agent itself
            state_dim (tuple): dimension of the state space
            action_dim (tuple): dimension of the action space
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
        """
        super().__init__(agent_config=agent_config, state_dim=state_dim, action_dim=action_dim, train_env=train_env, eval_env=eval_env)

        self.count = 0

        # fill the registry with the networks and their optimizers
        self._register_component("policy", ActorNetwork, action_dim, state_dim, agent_config.policy_lr)
        self._register_component("target_policy", ActorNetwork, action_dim, state_dim)
        self._register_component("critic_1", CriticNetwork, action_dim, state_dim, agent_config.critic_lr)
        self._register_component("critic_2", CriticNetwork, action_dim, state_dim, agent_config.critic_lr)
        self._register_component("target_critic_1", CriticNetwork, action_dim, state_dim)
        self._register_component("target_critic_2", CriticNetwork, action_dim, state_dim)

        # Synchronize target networks with online networks at initialization
        self._initialize_target_networks()

        # Initialize learning rate warmup schedulers for all optimizers
        # self._init_lr_schedulers() # not in combination with A-TD3

    def _select_action_train(self, state: np.ndarray) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Select an action using the deterministic policy with exploration noise.

        Args:
            state (np.ndarray): current state

        Returns:
            tuple[torch.Tensor, torch.Tensor]: action and its log probability
        """
        state = torch.tensor(state, dtype=torch.float32, device=self.device)
        action = self.networks["policy"](state)

        # exploration noise
        noise = torch.randn_like(action) * self.agent_config.exploration_noise
        action = action + noise
        action = action.clamp(-1, 1)  # RescaleAction wrapper rescales to [-1, 1]

        return action, None  # deterministic action but using the actor critic agent interface

    def _select_action_eval(self, state: np.ndarray) -> torch.Tensor:
        """Select the deterministic action.

        Args:
            state (np.ndarray): current state

        Returns:
            np.ndarray: selected action
        """
        state = torch.tensor(state, dtype=torch.float32, device=self.device)
        action = self.networks["policy"](state)
        action = action.clamp(-1, 1)  # RescaleAction wrapper rescales to [-1, 1]

        return action

    def _update_policy_network(self, states: torch.Tensor) -> torch.Tensor:
        """Policy network update step

        Args:
            states (torch.Tensor): batch of current states

        Returns:
            torch.Tensor: policy network loss
        """

        loss = -self.networks["critic_1"](states, self.networks["policy"](states)).mean()

        self.optimizers["policy"].zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.networks["policy"].parameters(), max_norm=self.agent_config.grad_clip_norm)
        self.optimizers["policy"].step()

        return loss

    def _update_critic_networks(
        self, states: torch.Tensor, actions: torch.Tensor, bellmann_target: torch.Tensor, weights: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the two critic networks

        Args:
            states (torch.Tensor): batch of current states
            actions (torch.Tensor): batch of current actions
            bellmann_target (torch.Tensor): batch of bellmann targets

        Returns:
            tuple[torch.Tensor, torch.Tensor]: losses of the two critic networks
        """
        # compute current q values
        q_1_pred = self.networks["critic_1"](states, actions)
        q_2_pred = self.networks["critic_2"](states, actions)

        # compute the losses of the critic networks
        if weights is None:
            loss_q1 = F.mse_loss(q_1_pred, bellmann_target)
            loss_q2 = F.mse_loss(q_2_pred, bellmann_target)
        else:
            weights = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
            loss_q1 = (weights * F.mse_loss(q_1_pred, bellmann_target, reduction="none")).mean()
            loss_q2 = (weights * F.mse_loss(q_2_pred, bellmann_target, reduction="none")).mean()

        # optimize soft q network 1
        self.optimizers["critic_1"].zero_grad()
        loss_q1.backward()
        torch.nn.utils.clip_grad_norm_(self.networks["critic_1"].parameters(), max_norm=self.agent_config.grad_clip_norm)
        self.optimizers["critic_1"].step()

        # optimize soft q network 2
        self.optimizers["critic_2"].zero_grad()
        loss_q2.backward()
        torch.nn.utils.clip_grad_norm_(self.networks["critic_2"].parameters(), max_norm=self.agent_config.grad_clip_norm)
        self.optimizers["critic_2"].step()

        return loss_q1, loss_q2

    def _train(
        self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor, weights: torch.Tensor = None
    ) -> tuple[dict, np.ndarray]:
        """Training loop of the TD3 Network

        Args:
            states (torch.Tensor): batch of states
            actions (torch.Tensor): batch of actions
            rewards (torch.Tensor): batch of rewards
            next_states (torch.Tensor): batch of next states
            dones (torch.Tensor): batch of done flags
            weights (torch.Tensor, optional): importance sampling weights for prioritized experience replay

        Returns:
            dict: training metrics to log to W&B
        """

        self.count += 1

        with torch.no_grad():
            # target policy smoothing
            noise = (torch.randn_like(actions) * self.agent_config.policy_noise).clamp(-self.agent_config.noise_clip, self.agent_config.noise_clip)
            next_actions = (self.networks["target_policy"](next_states) + noise).clamp(-1, 1)  # RescaleAction wrapper rescales to [-1, 1]

            # clipped double q-learning
            target_q1 = self.networks["target_critic_1"](next_states, next_actions)
            target_q2 = self.networks["target_critic_2"](next_states, next_actions)

            # compute bellmann target with min of the two target q networks
            bellmann_target = self._compute_bellmann_target(rewards, dones, torch.min(target_q1, target_q2))
            avg_q_value = torch.min(target_q1, target_q2).mean().item()

        # update the critic networks
        loss_q1, loss_q2 = self._update_critic_networks(states, actions, bellmann_target, weights=weights)

        metrics = {
            "loss_q1": loss_q1.item(),
            "loss_q2": loss_q2.item(),
            "avg_q_value": avg_q_value,
        }

        with torch.no_grad():
            td_errors = torch.abs(self.networks["critic_1"](states, actions) - bellmann_target).detach().cpu().numpy()

        # delayed update of the policy and target network
        if self.count % self.agent_config.update_frequency == 0:
            loss_p = self._update_policy_network(states)
            self._update_target_networks()

            metrics["loss_policy"] = loss_p.item()
            metrics["loss"] = (loss_q1 + loss_q2 + loss_p).item()
        else:
            metrics["loss"] = (loss_q1 + loss_q2).item()

        return metrics, td_errors
