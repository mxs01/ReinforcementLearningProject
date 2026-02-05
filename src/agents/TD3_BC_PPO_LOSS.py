"""
@author: Selina Mail
@fileoverview: This module contains the training logic and the arguments parser for the training script.
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from agents.base import AbstractActorCriticAgent
from typing import Optional, Dict

from configs.agents import TD3_BC_PPO_LOSS_AgentConfig


class ActorNetwork_TD3_BC_PPO_LOSS(nn.Module):
    def __init__(self, state_dim: np.ndarray, action_dim: np.ndarray) -> None:
        super(ActorNetwork_TD3_BC_PPO_LOSS, self).__init__()
        self.common = nn.Sequential(
            nn.Linear(state_dim[0], 400),
            nn.ReLU(),
            nn.Linear(400, 300),
            nn.Tanh(),
        )
        self.mu = nn.Linear(300, action_dim[0])
        self.log_std = nn.Parameter(torch.zeros(1, action_dim[0]))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            states (torch.Tensor): input states

        Returns:
            torch.Tensor: todo
        """
        x = self.common(states)
        mu = torch.tanh(self.mu(x))
        std = torch.exp(self.log_std)
        return mu, std


class CriticNetwork_TD3_BC_PPO_LOSS(torch.nn.Module):
    def __init__(self, state_dim: np.ndarray, action_dim: np.ndarray) -> None:
        """Implementation of a Critic Network as descibed in Addressing Function Approximation Error in Actor-Critic Methods (Fujimoto et al., 2018)

        Args:
            state_dim (np.ndarray): State dimension of the environment
            action_dim (np.ndarray): Continuous action dimension of the environment

        """
        super(CriticNetwork_TD3_BC_PPO_LOSS, self).__init__()
        # Placeholder for actual network layers
        self.mlp = nn.Sequential(nn.Linear(state_dim[0] + action_dim[0], 400), nn.ReLU(), nn.Linear(400, 300), nn.ReLU(), nn.Linear(300, 1))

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


class TD3_BC_PPO_LOSSAgent(AbstractActorCriticAgent):
    def __init__(self, agent_config: TD3_BC_PPO_LOSS_AgentConfig, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Constructor for a TD3_BC_PPO_LOSS Agent

        Args:
            agent_config (TD3_BC_PPO_LOSS_AgentConfig): configuration of the agent itself
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
        """
        super().__init__(agent_config=agent_config, state_dim=state_dim, action_dim=action_dim, train_env=train_env, eval_env=eval_env)

        self.count = 0
        
        # fill the registry with the networks and their optimizers
        self._register_component("policy", ActorNetwork_TD3_BC_PPO_LOSS, action_dim, state_dim, agent_config.policy_lr)
        self._register_component("target_policy", ActorNetwork_TD3_BC_PPO_LOSS, action_dim, state_dim)
        self._register_component("critic_1", CriticNetwork_TD3_BC_PPO_LOSS, action_dim, state_dim, agent_config.critic_lr)
        self._register_component("critic_2", CriticNetwork_TD3_BC_PPO_LOSS, action_dim, state_dim, agent_config.critic_lr)
        self._register_component("target_critic_1", CriticNetwork_TD3_BC_PPO_LOSS, action_dim, state_dim)
        self._register_component("target_critic_2", CriticNetwork_TD3_BC_PPO_LOSS, action_dim, state_dim)

    def _select_action_train(self, state: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
       
        state = torch.tensor(state, dtype=torch.float32, device=self.device)
        mu, std = self.networks["policy"](state)
        
        dist = torch.distributions.Normal(mu, std)
        action = dist.sample()
        log_probs = dist.log_prob(action).sum(-1, keepdim=True)
        # exploration noise
       
        action = action.clamp(-1, 1)  # RescaleAction wrapper rescales to [-1, 1]

        return action, log_probs

    def _select_action_eval(self, state: np.ndarray) -> torch.Tensor:
        """Select the deterministic action.

        Args:
            state (np.ndarray): current state

        Returns:
            np.ndarray: selected action
        """
        state = torch.tensor(state, dtype=torch.float32, device=self.device)
        mu, std = self.networks["policy"](state)
        action = mu.clamp(-1, 1)  # RescaleAction wrapper rescales to [-1, 1]

        return action
    
    def bc_only_update(self, batch) -> Dict[str, float]:
        """
        Supervised pre-training phase.
        Forces the actor to 'imitate' the actions in the buffer.
        """
        states, expert_actions, _, _, _, _ = batch
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        expert_actions = torch.as_tensor(expert_actions, dtype=torch.float32, device=self.device)
        
        # Get the current mean (mu) from the stochastic policy
        mu, _ = self.networks["policy"](states)
        
        # Simple Mean Squared Error loss
        loss_bc = F.mse_loss(mu, expert_actions)

        self.optimizers["policy"].zero_grad()
        loss_bc.backward()
        self.optimizers["policy"].step()

        return {"loss_bc_pretrain": loss_bc.item()}
    
    def training_step(self, batch, step: int, weights: torch.Tensor = None) -> tuple[dict, np.ndarray]:
        batch_tensors = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device) 
            for x in batch
        ]
        states, actions, rewards, next_states, dones, old_log_probs = batch_tensors

        # --- 1. UPDATE CRITICS (Twin TD3 Logic) ---
        with torch.no_grad():
            # Get next actions from the target policy
            next_mu, next_std = self.networks["target_policy"](next_states)
            # In Yuan et al, we use the distribution to sample next actions
            next_dist = torch.distributions.Normal(next_mu, next_std)
            next_actions = next_dist.sample().clamp(-1, 1)

            # Compute Bellman Target using the MIN of Twin Critics
            target_q1 = self.networks["target_critic_1"](next_states, next_actions)
            target_q2 = self.networks["target_critic_2"](next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
            
            bellman_target = rewards + (1 - dones) * self.agent_config.gamma * target_q

        # Standard TD3-style twin critic update
        loss_q1, loss_q2 = self._update_critic_networks(states, actions, bellman_target, weights)

        # --- 2. UPDATE ACTOR (PPO + BC Hybrid) ---
        # Yuan et al. suggest a delayed actor update (like TD3)
        if self.count % self.agent_config.policy_update_freq == 0:
            # Get current policy distribution
            mu, std = self.networks["policy"](states)
            dist = torch.distributions.Normal(mu, std)
            
            # Calculate PPO Ratio
            new_log_probs = dist.log_prob(actions).sum(axis=-1, keepdim=True)
            ratio = torch.exp(new_log_probs - old_log_probs)
            
            # Calculate Advantage using Twin Critics
            with torch.no_grad():
                current_q = torch.min(self.networks["critic_1"](states, actions), 
                                    self.networks["critic_2"](states, actions))
                advantage = current_q - current_q.mean() # Simple advantage estimation

            # Clipped PPO Objective
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1.0 - self.agent_config.eps_ppo, 1.0 + self.agent_config.eps_ppo) * advantage
            loss_ppo = -torch.min(surr1, surr2).mean()

            # Behavior Cloning (Enhancement term)
            loss_bc = F.mse_loss(mu, actions)

            # Entropy (Exploration)
            loss_entropy = -dist.entropy().mean()

            # Combined Loss (The Yuan et al. Equation)
            total_policy_loss = loss_ppo + (self.agent_config.alpha_bc * loss_bc) + (0.01 * loss_entropy)

            self.optimizers["policy"].zero_grad()
            total_policy_loss.backward()
            self.optimizers["policy"].step()
            
            self._update_target_networks() # Polyak update (Soft update)

        # Return metrics for logging
        metrics = {
            "loss_q": (loss_q1 + loss_q2).item(),
            "loss_ppo": loss_ppo.item(),
            "loss_bc": loss_bc.item()
        }
        
        # Calculate TD-error for Prioritized Replay Buffer
        td_error = torch.abs(self.networks["critic_1"](states, actions) - bellman_target).detach().cpu().numpy()
        
        return metrics, td_error

    def _update_policy_network(self, states: torch.Tensor, actions: torch.Tensor, old_log_pobs: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Policy network update step

        Args:
            states (torch.Tensor): batch of current states

        Returns:
            Dict[str, torch.Tensor]: policy loss, bc loss, policy difference
        """
        mu, std = self.networks["policy"](states)
        dist = torch.distributions.Normal(mu, std)
        
        new_log_probs = dist.log_prob(actions).sum(-1, keepdim=True)
        ratio = torch.exp(new_log_probs - old_log_pobs)
        
        with torch.no_grad():
            q1_vals = self.networks["critic_1"](states, actions)
            q2_vals = self.networks["critic_2"](states, actions)
            q_vals = torch.min(q1_vals, q2_vals)
        
        surr1 = ratio * q_vals
        surr2 = torch.clamp(ratio, 1.0 - self.agent_config.eps_ppo, 1.0 + self.agent_config.eps_ppo) * q_vals
        loss_ppo = -torch.min(surr1, surr2).mean()
        # Calculate behavior cloning loss
        loss_bc = F.mse_loss(mu, actions)
        
        loss_entropy = -dist.entropy().mean()
        
        loss = loss_ppo + self.agent_config.alpha_entropy * loss_entropy + self.agent_config.alpha_bc * loss_bc
        
        self.optimizers["policy"].zero_grad()
        loss.backward()
        self.optimizers["policy"].step()
        
        return {
            "loss_policy": loss,
            "loss_bc": loss_bc.detach(),
            "entropy": -loss_entropy.detach()
        }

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
        self.optimizers["critic_1"].step()

        # optimize soft q network 2
        self.optimizers["critic_2"].zero_grad()
        loss_q2.backward()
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
        if self.count % self.agent_config.policy_update_freq == 0:
            policy_results_dict = self._update_policy_network(states, actions)
            self._update_target_networks()
            
            metrics.update({k: v.item() for k,v in policy_results_dict.items()})
            metrics["loss"] = (loss_q1 + loss_q2 + policy_results_dict["loss_policy"]).item()
        else:
            metrics["loss"] = (loss_q1 + loss_q2).item()

        return metrics, td_errors
