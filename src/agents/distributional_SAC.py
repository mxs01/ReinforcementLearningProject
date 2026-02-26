"""
    @fileoverview: This module implements the distributional sac extension of the standard SAC.
"""

from .SAC import SACAgent, ActorNetwork
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from configs.agents import DistributionalSACAgentConfig
from risk_models import get_risk_distortion, BaseRiskDistortion
from .registry import register_rl_agent


class SoftQNetworkQuantiles(torch.nn.Module):
    def __init__(self, state_dim: np.ndarray, action_dim: np.ndarray, hidden_sizes: list[int], num_quantiles: int = 32) -> None:
        """Network, which outputs quantiles instead of scalars as used in SAC

        Args:
            state_dim (np.ndarray): State dimension 
            action_dim (np.ndarray): action dimension
            hidden_sizes (list[int]): List of hidden layer sizes.
            num_quantiles (int): Number of quantiles to output. Defaults to 32.
        """

        super(SoftQNetworkQuantiles, self).__init__()

        self.num_quantiles = num_quantiles

        layers = []
        prev_size = state_dim[0] + action_dim[0]
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_size, h))
            layers.append(nn.ReLU())
            prev_size = h
        layers.append(nn.Linear(prev_size, self.num_quantiles))

        self.mlp = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass of quantile Q-network.

        Args:
            state (torch.Tensor): current state [batch_size, state_dim]
            action (torch.Tensor): selected action [batch_size, action_dim]

        Returns:
            torch.Tensor: quantile Q-values [batch_size, num_quantiles]
        """

        out_action = torch.cat([state, action], dim=-1)
        out = self.mlp(out_action)
        return out


@register_rl_agent("DISTRIBUTIONAL_SAC")
class DistributionalSAC(SACAgent):
    def __init__(self, agent_config: DistributionalSACAgentConfig, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Constructor for a Distributional SAC Agent.

        Args:
            agent_config (DistributionalSACAgentConfig): configuration of the agent
            state_dim (tuple): state dimension of the environment
            action_dim (tuple): action dimension of the environment
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
        """

        super(SACAgent, self).__init__(
            agent_config=agent_config,
            state_dim=state_dim,
            action_dim=action_dim,
            train_env=train_env,
            eval_env=eval_env,
        )

        if not agent_config.hidden_sizes:
            raise ValueError(
                "hidden_sizes must be specified in the agent_config for DistributionalSAC.")

        hidden_sizes = agent_config.hidden_sizes
        num_quantiles = agent_config.num_quantiles

        # Register policy network (reuses SAC's ActorNetwork)
        self._register_component("policy", ActorNetwork, action_dim,
                                 state_dim, agent_config.policy_lr, hidden_sizes=hidden_sizes)

        # Register quantile critic networks
        self._register_component("soft_qnet_1", SoftQNetworkQuantiles, action_dim, state_dim,
                                 agent_config.critic_lr, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)
        self._register_component("soft_qnet_2", SoftQNetworkQuantiles, action_dim, state_dim,
                                 agent_config.critic_lr, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)
        self._register_component("target_soft_qnet_1", SoftQNetworkQuantiles, action_dim,
                                 state_dim, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)
        self._register_component("target_soft_qnet_2", SoftQNetworkQuantiles, action_dim,
                                 state_dim, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)

        self._init_alpha(action_dim)

        self._quantile_tau = torch.arange(
            0.5 / num_quantiles,
            1.0,
            1.0 / num_quantiles,
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(0)

        self._initialize_target_networks()

        self._init_lr_schedulers()

        self._risk_distortion: BaseRiskDistortion = get_risk_distortion(
            agent_config.risk_distortion)
        self._risk_train_steps: int = 0

        self._cached_risk_weights: torch.Tensor = self._build_risk_weights(
            self._effective_risk_param())

    def _effective_risk_param(self) -> float:
        """computes the effective risk parameter, which is changing during annealing.

        Returns:
            float: current risk parameter
        """
        cfg = self.agent_config
        target = cfg.risk_param

        if not cfg.risk_schedule:
            return target

        neutral = self._risk_distortion.neutral_param
        progress = min(self._risk_train_steps /
                       max(cfg.risk_schedule_steps, 1), 1.0)
        return neutral + (target - neutral) * progress

    def _build_risk_weights(self, param: float) -> torch.Tensor:
        """Helper function to weight to compute the quantile risk weight.

        Args:
            param (float): parameter

        Returns:
            torch.Tensor: weight for quantile
        """
        return self._risk_distortion.compute_weights(self._quantile_tau, param)

    def _update_risk_weights(self) -> None:
        """Update the risk weights based on effective risk param
        """
        if self.agent_config.risk_schedule:
            self._cached_risk_weights = self._build_risk_weights(
                self._effective_risk_param())

    def _debug_risk_weights_entropy(self) -> float:
        """Debug function to check wether risk modelling moves the distribution from neutral to risk model

        Returns:
            float: _description_
        """
        w = self._cached_risk_weights.squeeze(0)
        # Clamp to avoid log(0)
        w = w.clamp(min=1e-12)
        return -(w * w.log()).sum().item()

    def _compute_bellmann_target(self, rewards: torch.Tensor, dones: torch.Tensor, next_q_values: torch.Tensor) -> torch.Tensor:
        """Compute the per-quantile Bellman target for distributional SAC.
        Args:
            rewards (torch.Tensor): [batch_size, 1]
            dones (torch.Tensor): [batch_size, 1]
            next_q_values (torch.Tensor): [batch_size, num_quantiles]

        Returns:
            torch.Tensor: per-quantile Bellman targets [batch_size, num_quantiles]
        """
        return rewards + self.agent_config.gamma * (1 - dones) * next_q_values

    def _update_policy_network(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Policy network update using risk-weighted quantile Q-values.

        Args:
            states (torch.Tensor): batch of current states [batch_size, state_dim]

        Returns:
            tuple[torch.Tensor, torch.Tensor]: policy loss, detached log_prob for alpha update
        """
        action, log_prob_action = self._select_action_train(states)

        q1 = self.networks["soft_qnet_1"](states, action)
        q2 = self.networks["soft_qnet_2"](states, action)

        risk_w = self._cached_risk_weights
        q1_risk = (q1 * risk_w).sum(dim=-1, keepdim=True)
        q2_risk = (q2 * risk_w).sum(dim=-1, keepdim=True)
        q_min = torch.min(q1_risk, q2_risk)

        alpha = self._current_alpha().detach()
        loss = (alpha * log_prob_action - q_min).mean()

        self.optimizers["policy"].zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.networks["policy"].parameters(), max_norm=self.agent_config.grad_clip_norm)
        self.optimizers["policy"].step()
        return loss, log_prob_action.detach()

    def _compute_quantile_loss(self, q_pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Utility method to compute the quantile Huber loss.
        Args:
            q_pred (torch.Tensor): predicted quantile values [batch, N]
            target (torch.Tensor): target quantile values [batch, N]

        Returns:
            tuple[torch.Tensor, torch.Tensor]: per-sample loss
        """

        q_expanded = q_pred.unsqueeze(2)
        target_expanded = target.unsqueeze(1)

        td_errors = target_expanded - q_expanded

        abs_td = td_errors.abs()
        huber_loss = torch.where(
            abs_td <= 1.0, 0.5 * td_errors.pow(2), abs_td - 0.5)

        # Quantile weights: |tau_i - 1(delta < 0)|
        tau = self._quantile_tau.unsqueeze(2)
        quantile_weight = torch.abs(
            tau - (td_errors.detach() < 0).float())

        per_sample_loss = (quantile_weight * huber_loss).mean(dim=2).sum(dim=1)

        return per_sample_loss, per_sample_loss.mean()

    def _update_critic_networks(
        self, states: torch.Tensor, actions: torch.Tensor, soft_bellmann_target: torch.Tensor, weights: torch.Tensor = None
    ) -> tuple[float, float, torch.Tensor]:
        """Update the two quantile critic networks using quantile Huber loss.

        Args:
            states (torch.Tensor): [batch_size, state_dim]
            actions (torch.Tensor): [batch_size, action_dim]
            soft_bellmann_target (torch.Tensor): [batch_size, num_quantiles] per-quantile targets
            weights (torch.Tensor, optional): [batch_size, 1] PER importance sampling weights

        Returns:
            tuple[float, float, torch.Tensor]: loss critic 1, loss critic 2, TD errors 
        """

        q1_pred = self.networks["soft_qnet_1"](states, actions)
        q2_pred = self.networks["soft_qnet_2"](states, actions)

        per_sample_loss_1, _ = self._compute_quantile_loss(
            q1_pred, soft_bellmann_target)
        per_sample_loss_2, _ = self._compute_quantile_loss(
            q2_pred, soft_bellmann_target)

        if weights is not None:
            # [batch]
            weights_flat = weights.squeeze(
                -1) if weights.dim() > 1 else weights
            quantile_loss_1 = (weights_flat * per_sample_loss_1).mean()
            quantile_loss_2 = (weights_flat * per_sample_loss_2).mean()
        else:
            quantile_loss_1 = per_sample_loss_1.mean()
            quantile_loss_2 = per_sample_loss_2.mean()

        # Optimize soft Q-network 1
        self.optimizers["soft_qnet_1"].zero_grad()
        quantile_loss_1.backward()
        torch.nn.utils.clip_grad_norm_(
            self.networks["soft_qnet_1"].parameters(), self.agent_config.grad_clip_norm)
        self.optimizers["soft_qnet_1"].step()

        # Optimize soft Q-network 2
        self.optimizers["soft_qnet_2"].zero_grad()
        quantile_loss_2.backward()
        torch.nn.utils.clip_grad_norm_(
            self.networks["soft_qnet_2"].parameters(), self.agent_config.grad_clip_norm)
        self.optimizers["soft_qnet_2"].step()

        td_errors = (
            (
                per_sample_loss_1.detach()
                +
                # [batch, 1]
                per_sample_loss_2.detach()
            )
            / 2
        ).unsqueeze(-1)

        return quantile_loss_1.item(), quantile_loss_2.item(), td_errors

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
        self._risk_train_steps += 1
        self._update_risk_weights()

        next_actions, log_prob_next_actions = self._soft_policy_evaluation(
            next_states)

        target_q1, target_q2 = self._compute_target_q_values(
            next_states, next_actions)

        mean_q1 = target_q1.mean(dim=-1, keepdim=True)
        mean_q2 = target_q2.mean(dim=-1, keepdim=True)

        use_q1 = (mean_q1 <= mean_q2).expand_as(
            target_q1) 
        q_target = torch.where(use_q1, target_q1, target_q2)

        soft_bellmann_target = self._compute_soft_bellmann_target(
            rewards, dones, q_target, log_prob_next_actions).detach()

        loss_q1, loss_q2, td_errors = self._update_critic_networks(
            states, actions, soft_bellmann_target, weights)

        loss_p, log_prob_action = self._update_policy_network(states)

        alpha_loss, alpha = self._update_alpha(log_prob_action)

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
            "risk_param_effective": self._effective_risk_param(),
            "risk_weights_entropy": self._debug_risk_weights_entropy(),
            "loss": (loss_q1 + loss_q2 + loss_p.item()),
        }, td_errors.cpu().numpy()
