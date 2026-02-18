"""
@fileoverview: This file implements the Distributional Soft Actor-Critic (SAC) algorithm for reinforcement learning.
@description: The Distributional SAC algorithm extends the standard SAC by modeling the distribution of returns rather than just the expected return. This allows the agent to capture more information about the uncertainty in the environment, which can lead to improved performance in certain tasks. The implementation includes the necessary components such as the policy network, value network, and the training loop for updating the networks based on the collected experience.
"""

from .SAC import SACAgent
from typing import Optional
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.agents import DistributionalSACAgentConfig


class ActorNetwork(nn.Module):
    def __init__(self, state_dim: np.ndarray, action_dim: np.ndarray, hidden_sizes: Optional[list[int]] = None) -> None:
        """Implementation of a Actor Network as descibed in Soft Actor-Critic Algorithms and Applications (Haarnoja et al 2019)

        Args:
            state_dim (np.ndarray): State dimension of the environment
            action_dim (np.ndarray): Continuous action dimension of the environment
            hidden_sizes (list[int]): List of hidden layer sizes. Defaults to [256, 256].

        """
        super(ActorNetwork, self).__init__()
        self.action_dim = action_dim

        if hidden_sizes is None:
            hidden_sizes = [256, 256]

        layers = []
        prev_size = state_dim[0]
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_size, h))
            layers.append(nn.ReLU())
            prev_size = h

        self.mlp = nn.Sequential(*layers)

        # output 1 mu and 1 log_std per action dimension
        self.mu_head = nn.Linear(prev_size, action_dim[0])
        self.log_std_head = nn.Linear(prev_size, action_dim[0])

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Forward pass which returns mu and sigma that describe the stochastic policy.

        Args:
            states (torch.Tensor): input states

        Returns:
            torch.Tensor: mu and log_std tensors
        """

        latent_features = self.mlp(states)
        # extract mu and sigma from output
        mu = self.mu_head(latent_features)
        log_std = self.log_std_head(latent_features)
        return mu, log_std


class SoftQNetworkQuantiles(torch.nn.Module):
    def __init__(self, state_dim: np.ndarray, action_dim: np.ndarray, hidden_sizes: Optional[list[int]] = None, num_quantiles: int = 32) -> None:
        """Implementation of a SoftQNetwork used as a Critic in SAC v2

        Args:
            state_dim (np.ndarray): State dimension of the environment
            action_dim (np.ndarray): Continuous action dimension of the environment
            hidden_sizes (list[int]): List of hidden layer sizes. Defaults to [256, 256].
        """

        super(SoftQNetworkQuantiles, self).__init__()

        self.num_quantiles = num_quantiles

        if hidden_sizes is None:
            hidden_sizes = [256, 256]

        layers = []
        prev_size = state_dim[0] + action_dim[0]
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_size, h))
            layers.append(nn.ReLU())
            prev_size = h
        layers.append(nn.Linear(prev_size, self.num_quantiles))

        self.mlp = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass of soft q network

        Args:
            state (torch.Tensor): current state
            action (torch.Tensor): selected action

        Returns:
            torch.Tensor: Q-values
        """

        out_action = torch.cat([state, action], dim=-1)
        out = self.mlp(out_action)
        return out


class DistributionalSAC(SACAgent):
    def __init__(self, agent_config: DistributionalSACAgentConfig, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Constructor for a Distributional SAC Agent.

        Extends SACAgent by replacing scalar Q-networks with quantile Q-networks
        (QR-DQN style). The parent constructor registers scalar networks, alpha,
        target networks, and LR schedulers. We then re-register the critic networks
        with quantile variants and re-sync targets.

        Args:
            agent_config (DistributionalSACAgentConfig): configuration of the agent
            state_dim (tuple): state dimension of the environment
            action_dim (tuple): action dimension of the environment
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
        """
        super().__init__(agent_config=agent_config, state_dim=state_dim, action_dim=action_dim, train_env=train_env, eval_env=eval_env)

        hidden_sizes = getattr(agent_config, "hidden_sizes", [256, 256])
        num_quantiles = agent_config.num_quantiles

        # Re-register critic networks with quantile variants (overwrites the scalar
        # ones from SACAgent.__init__). Policy and alpha are kept from the parent.
        self._register_component("soft_qnet_1", SoftQNetworkQuantiles, action_dim, state_dim, agent_config.critic_lr, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)
        self._register_component("soft_qnet_2", SoftQNetworkQuantiles, action_dim, state_dim, agent_config.critic_lr, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)
        self._register_component("target_soft_qnet_1", SoftQNetworkQuantiles, action_dim, state_dim, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)
        self._register_component("target_soft_qnet_2", SoftQNetworkQuantiles, action_dim, state_dim, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)

        # Quantile midpoints tau_i = (2*i + 1) / (2*N) for i in [0, N-1]
        # Shape: [1, num_quantiles] for broadcasting against [batch, num_quantiles, num_quantiles]
        self._quantile_tau = torch.arange(0.5 / num_quantiles, 1.0, 1.0 / num_quantiles, device=self.device, dtype=torch.float32).unsqueeze(0)  # [1, num_quantiles]

        # Re-sync target networks with the new quantile critics
        self._initialize_target_networks()

        # Re-initialize LR schedulers for the new optimizers
        self._init_lr_schedulers()

    def _compute_target_q_values(self, next_states: torch.Tensor, next_actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute target Q-value quantiles from the target networks.

        Args:
            next_states (torch.Tensor): batch of next states [batch_size, state_dim]
            next_actions (torch.Tensor): batch of next actions [batch_size, action_dim]

        Returns:
            tuple[torch.Tensor, torch.Tensor]: target quantiles from each network,
                each of shape [batch_size, num_quantiles]
        """
        with torch.no_grad():
            target_q1 = self.networks["target_soft_qnet_1"](next_states, next_actions)
            target_q2 = self.networks["target_soft_qnet_2"](next_states, next_actions)
        return target_q1, target_q2

    def _compute_soft_bellmann_target(self, rewards: torch.Tensor, dones: torch.Tensor, min_q_target: torch.Tensor, log_prob_next_actions: torch.Tensor) -> torch.Tensor:
        """Compute per-quantile soft Bellman targets using learned alpha.

        Args:
            rewards (torch.Tensor): [batch_size, 1]
            dones (torch.Tensor): [batch_size, 1]
            min_q_target (torch.Tensor): [batch_size, num_quantiles] element-wise min of target quantiles
            log_prob_next_actions (torch.Tensor): [batch_size, 1]

        Returns:
            torch.Tensor: per-quantile Bellman targets [batch_size, num_quantiles]
        """
        alpha = self._current_alpha().detach()
        # Entropy bonus is scalar per sample, broadcast across quantiles
        v_tilde = min_q_target - alpha * log_prob_next_actions  # [batch, num_quantiles]
        q_clip = getattr(self.agent_config, "q_value_clip", 100.0)
        target = rewards + self.agent_config.gamma * (1 - dones) * v_tilde
        return torch.clamp(target, -q_clip, q_clip)

    def _update_policy_network(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Policy network update using the mean of quantile Q-values.

        The policy gradient uses the mean across quantiles as the Q-value estimate,
        which corresponds to the expected return under the learned distribution.

        Args:
            states (torch.Tensor): batch of current states [batch_size, state_dim]

        Returns:
            tuple[torch.Tensor, torch.Tensor]: policy loss, detached log_prob for alpha update
        """
        action, log_prob_action = self._select_action_train(states)

        # Mean across quantiles gives the expected Q-value estimate
        q1_mean = self.networks["soft_qnet_1"](states, action).mean(dim=-1, keepdim=True)  # [batch, 1]
        q2_mean = self.networks["soft_qnet_2"](states, action).mean(dim=-1, keepdim=True)  # [batch, 1]
        q_min = torch.min(q1_mean, q2_mean)

        alpha = self._current_alpha().detach()
        loss = (alpha * log_prob_action - q_min).mean()

        self.optimizers["policy"].zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.networks["policy"].parameters(), max_norm=self.agent_config.grad_clip_norm)
        self.optimizers["policy"].step()
        return loss, log_prob_action.detach()

    def _update_critic_networks(self, states: torch.Tensor, actions: torch.Tensor, soft_bellmann_target: torch.Tensor, weights: torch.Tensor = None) -> tuple[float, float]:
        """Update the two quantile critic networks using quantile Huber loss.

        Uses the full cross-product of predicted and target quantiles to compute
        the quantile regression loss as described in QR-DQN (Dabney et al. 2018).

        Args:
            states (torch.Tensor): [batch_size, state_dim]
            actions (torch.Tensor): [batch_size, action_dim]
            soft_bellmann_target (torch.Tensor): [batch_size, num_quantiles] per-quantile targets
            weights (torch.Tensor, optional): [batch_size, 1] PER importance sampling weights

        Returns:
            tuple[float, float]: scalar losses of the two critic networks
        """

        # Predicted quantiles: [batch, N]
        q1_pred = self.networks["soft_qnet_1"](states, actions)
        q2_pred = self.networks["soft_qnet_2"](states, actions)

        # Expand for cross-product:
        #   q_pred:  [batch, N, 1]  (predicted quantile i)
        #   target:  [batch, 1, N]  (target quantile j)
        #   result:  [batch, N, N]  (all pairs)
        target_expanded = soft_bellmann_target.unsqueeze(1)  # [batch, 1, N]

        q1_expanded = q1_pred.unsqueeze(2)  # [batch, N, 1]
        q2_expanded = q2_pred.unsqueeze(2)  # [batch, N, 1]

        # TD errors: [batch, N_pred, N_target]
        td_errors_1 = target_expanded - q1_expanded
        td_errors_2 = target_expanded - q2_expanded

        # Element-wise Huber loss: [batch, N_pred, N_target]
        huber_loss_1 = F.smooth_l1_loss(q1_expanded.expand_as(td_errors_1), target_expanded.expand_as(td_errors_1), reduction="none")
        huber_loss_2 = F.smooth_l1_loss(q2_expanded.expand_as(td_errors_2), target_expanded.expand_as(td_errors_2), reduction="none")

        # Quantile weights: |tau_i - 1(delta < 0)|
        # self._quantile_tau is [1, N], reshape to [1, N, 1] to broadcast over target dim
        tau = self._quantile_tau.unsqueeze(2)  # [1, N, 1]
        quantile_weight_1 = torch.abs(tau - (td_errors_1.detach() < 0).float())  # [batch, N, N]
        quantile_weight_2 = torch.abs(tau - (td_errors_2.detach() < 0).float())  # [batch, N, N]

        # Per-sample loss: mean over both quantile dimensions -> [batch]
        per_sample_loss_1 = (quantile_weight_1 * huber_loss_1).mean(dim=(1, 2))
        per_sample_loss_2 = (quantile_weight_2 * huber_loss_2).mean(dim=(1, 2))

        # Apply PER importance sampling weights before batch mean
        if weights is not None:
            weights_flat = weights.squeeze(-1) if weights.dim() > 1 else weights  # [batch]
            quantile_loss_1 = (weights_flat * per_sample_loss_1).mean()
            quantile_loss_2 = (weights_flat * per_sample_loss_2).mean()
        else:
            quantile_loss_1 = per_sample_loss_1.mean()
            quantile_loss_2 = per_sample_loss_2.mean()

        # Optimize soft Q-network 1
        self.optimizers["soft_qnet_1"].zero_grad()
        quantile_loss_1.backward()
        torch.nn.utils.clip_grad_norm_(self.networks["soft_qnet_1"].parameters(), self.agent_config.grad_clip_norm)
        self.optimizers["soft_qnet_1"].step()

        # Optimize soft Q-network 2
        self.optimizers["soft_qnet_2"].zero_grad()
        quantile_loss_2.backward()
        torch.nn.utils.clip_grad_norm_(self.networks["soft_qnet_2"].parameters(), self.agent_config.grad_clip_norm)
        self.optimizers["soft_qnet_2"].step()

        return quantile_loss_1.item(), quantile_loss_2.item()

    def _train(
        self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor, weights: torch.Tensor = None
    ) -> tuple[dict, np.ndarray]:
        """Training loop for Distributional SAC with quantile critics.

        Args:
            states (torch.Tensor): [batch_size, state_dim]
            actions (torch.Tensor): [batch_size, action_dim]
            rewards (torch.Tensor): [batch_size, 1]
            next_states (torch.Tensor): [batch_size, state_dim]
            dones (torch.Tensor): [batch_size, 1]
            weights (torch.Tensor, optional): PER importance sampling weights

        Returns:
            tuple[dict, np.ndarray]: training metrics dict, TD errors for PER priority updates
        """
        # Compute next actions and log probabilities
        next_actions, log_prob_next_actions = self._soft_policy_evaluation(next_states)

        # Compute target quantile values: each [batch, num_quantiles]
        target_q1, target_q2 = self._compute_target_q_values(next_states, next_actions)

        # Element-wise min across the two target networks: [batch, num_quantiles]
        q_target = torch.min(target_q1, target_q2)

        # Per-quantile soft Bellman target: [batch, num_quantiles]
        soft_bellmann_target = self._compute_soft_bellmann_target(rewards, dones, q_target, log_prob_next_actions)

        # TD errors for PER: use mean across quantiles as scalar priority
        with torch.no_grad():
            q1_current = self.networks["soft_qnet_1"](states, actions)  # [batch, N]
            q2_current = self.networks["soft_qnet_2"](states, actions)  # [batch, N]
            # Mean absolute error across quantiles, averaged over the two critics
            td_errors = (
                ((torch.abs(q1_current - soft_bellmann_target).mean(dim=-1, keepdim=True) + torch.abs(q2_current - soft_bellmann_target).mean(dim=-1, keepdim=True)) / 2)
                .detach()
                .cpu()
                .numpy()
            )

        # Update critic networks
        loss_q1, loss_q2 = self._update_critic_networks(states, actions, soft_bellmann_target, weights)

        # Update policy network
        loss_p, log_prob_action = self._update_policy_network(states)

        # Update entropy temperature (alpha)
        alpha_loss, alpha = self._update_alpha(log_prob_action)

        # Polyak-update target networks
        self._update_target_networks()

        with torch.no_grad():
            avg_entropy = -log_prob_action.mean().item()
            avg_q_value = q_target.mean().item()
            alpha_value = alpha.item() if isinstance(alpha, torch.Tensor) else float(alpha)
            alpha_loss_value = alpha_loss.item() if alpha_loss is not None else 0.0

        return {
            "loss_q1": loss_q1,
            "loss_q2": loss_q2,
            "loss_policy": loss_p.item(),
            "avg_entropy": avg_entropy,
            "avg_q_value": avg_q_value,
            "alpha": alpha_value,
            "alpha_loss": alpha_loss_value,
            "loss": (loss_q1 + loss_q2 + loss_p.item()),
        }, td_errors
