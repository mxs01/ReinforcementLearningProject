"""
@fileoverview: This file implements the Distributional Soft Actor-Critic (SAC) algorithm for reinforcement learning.
@description: The Distributional SAC algorithm extends the standard SAC by modeling the distribution of returns rather
than just the expected return. This allows the agent to capture more information about the uncertainty in the environment,
which can lead to improved performance in certain tasks. The implementation uses Quantile Regression (QR-DQN style)
critics following Dabney et al. 2018, combined with the SAC entropy-regularized policy optimization framework.
"""

from .SAC import SACAgent, ActorNetwork
from typing import Optional
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from configs.agents import DistributionalSACAgentConfig


class SoftQNetworkQuantiles(torch.nn.Module):
    def __init__(self, state_dim: np.ndarray, action_dim: np.ndarray, hidden_sizes: Optional[list[int]] = None, num_quantiles: int = 32) -> None:
        """Quantile Q-network that outputs N quantile values instead of a scalar.

        Args:
            state_dim (np.ndarray): State dimension of the environment
            action_dim (np.ndarray): Continuous action dimension of the environment
            hidden_sizes (list[int]): List of hidden layer sizes. Defaults to [256, 256].
            num_quantiles (int): Number of quantiles to output. Defaults to 32.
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


class DistributionalSAC(SACAgent):
    def __init__(self, agent_config: DistributionalSACAgentConfig, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Constructor for a Distributional SAC Agent.

        Extends SACAgent by replacing scalar Q-networks with quantile Q-networks
        (QR-DQN style). Calls AbstractActorCriticAgent.__init__ directly to avoid
        constructing and immediately discarding the scalar critic networks that
        SACAgent.__init__ would register.

        Args:
            agent_config (DistributionalSACAgentConfig): configuration of the agent
            state_dim (tuple): state dimension of the environment
            action_dim (tuple): action dimension of the environment
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
        """
        # Skip SACAgent.__init__ to avoid constructing scalar Q-networks that
        # would be immediately overwritten. Go directly to the abstract base.
        super(SACAgent, self).__init__(
            agent_config=agent_config,
            state_dim=state_dim,
            action_dim=action_dim,
            train_env=train_env,
            eval_env=eval_env,
        )

        hidden_sizes = getattr(agent_config, "hidden_sizes", [256, 256])
        num_quantiles = agent_config.num_quantiles

        # Register policy network (reuses SAC's ActorNetwork)
        self._register_component("policy", ActorNetwork, action_dim, state_dim, agent_config.policy_lr, hidden_sizes=hidden_sizes)

        # Register quantile critic networks
        self._register_component("soft_qnet_1", SoftQNetworkQuantiles, action_dim, state_dim, agent_config.critic_lr, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)
        self._register_component("soft_qnet_2", SoftQNetworkQuantiles, action_dim, state_dim, agent_config.critic_lr, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)
        self._register_component("target_soft_qnet_1", SoftQNetworkQuantiles, action_dim, state_dim, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)
        self._register_component("target_soft_qnet_2", SoftQNetworkQuantiles, action_dim, state_dim, hidden_sizes=hidden_sizes, num_quantiles=num_quantiles)

        # Temperature (alpha) handling — same as SACAgent
        self.target_entropy = torch.tensor(
            agent_config.target_entropy if agent_config.target_entropy is not None else -0.5 * float(action_dim[0]),
            device=self.device,
        )
        if agent_config.auto_alpha:
            init_log_alpha = float(np.log(agent_config.alpha_init))
            self.log_alpha = torch.tensor(init_log_alpha, dtype=torch.float32, device=self.device, requires_grad=True)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=agent_config.alpha_lr)
        else:
            self.log_alpha = None
            self.alpha_optimizer = None

        # Quantile midpoints tau_i = (2*i + 1) / (2*N) for i in [0, N-1]
        # Shape: [1, num_quantiles] for broadcasting against [batch, num_quantiles, num_quantiles]
        self._quantile_tau = torch.arange(
            0.5 / num_quantiles,
            1.0,
            1.0 / num_quantiles,
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(0)  # [1, num_quantiles]

        # Synchronize target networks with online networks
        self._initialize_target_networks()

        # Initialize learning rate warmup schedulers
        self._init_lr_schedulers()

    def _compute_bellmann_target(self, rewards: torch.Tensor, dones: torch.Tensor, next_q_values: torch.Tensor) -> torch.Tensor:
        """Compute the Bellman target WITHOUT per-quantile clipping.

        The base class clamps the target to [-q_clip, q_clip] which is fine for
        scalar Q-values but destroys the distributional structure: extreme
        quantiles pile up at the clamp boundaries, collapsing the learned
        distribution and corrupting the QR loss signal.

        Args:
            rewards (torch.Tensor): [batch_size, 1]
            dones (torch.Tensor): [batch_size, 1]
            next_q_values (torch.Tensor): [batch_size, num_quantiles]

        Returns:
            torch.Tensor: per-quantile Bellman targets [batch_size, num_quantiles]
        """
        return rewards + self.agent_config.gamma * (1 - dones) * next_q_values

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

        Delegates the r + gamma * (1 - d) * V computation to the parent's
        _compute_bellmann_target to avoid duplicating clipping logic.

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
        return self._compute_bellmann_target(rewards=rewards, dones=dones, next_q_values=v_tilde)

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

    def _compute_quantile_loss(self, q_pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the quantile Huber (QR) loss for a single critic network.

        Uses the full cross-product of predicted and target quantiles as described
        in QR-DQN (Dabney et al. 2018).

        Args:
            q_pred (torch.Tensor): predicted quantile values [batch, N]
            target (torch.Tensor): target quantile values [batch, N]

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - per_sample_loss: [batch] per-sample quantile loss for PER priorities
                - scalar_loss: mean loss for gradient update
        """
        # Expand for cross-product:
        #   q_pred:  [batch, N, 1]  (predicted quantile i)
        #   target:  [batch, 1, N]  (target quantile j)
        q_expanded = q_pred.unsqueeze(2)  # [batch, N, 1]
        target_expanded = target.unsqueeze(1)  # [batch, 1, N]

        # TD errors: [batch, N_pred, N_target]
        td_errors = target_expanded - q_expanded

        # Element-wise Huber loss (kappa=1.0): computed directly on td_errors
        # to avoid PyTorch broadcasting warnings from smooth_l1_loss when
        # input and target have different shapes ([batch,N,1] vs [batch,1,N]).
        abs_td = td_errors.abs()
        huber_loss = torch.where(abs_td <= 1.0, 0.5 * td_errors.pow(2), abs_td - 0.5)

        # Quantile weights: |tau_i - 1(delta < 0)|
        # self._quantile_tau is [1, N], reshape to [1, N, 1] to broadcast over target dim
        tau = self._quantile_tau.unsqueeze(2)  # [1, N, 1]
        quantile_weight = torch.abs(tau - (td_errors.detach() < 0).float())  # [batch, N, N]

        # Per-sample loss: mean over both predicted (dim=1) and target (dim=2)
        # quantile dimensions. This keeps the critic loss on the same scale as
        # the actor loss (which uses .mean() over a scalar Q-value), preventing
        # a ~Nx gradient imbalance that causes critic losses to diverge while
        # the actor cannot keep up.
        per_sample_loss = (quantile_weight * huber_loss).mean(dim=(1, 2))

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
            tuple[float, float, torch.Tensor]:
                - scalar loss of critic 1
                - scalar loss of critic 2
                - per-sample TD error proxy for PER priorities [batch, 1]
        """

        # Predicted quantiles: [batch, N]
        q1_pred = self.networks["soft_qnet_1"](states, actions)
        q2_pred = self.networks["soft_qnet_2"](states, actions)

        # Compute per-sample and scalar losses for both critics
        per_sample_loss_1, _ = self._compute_quantile_loss(q1_pred, soft_bellmann_target)
        per_sample_loss_2, _ = self._compute_quantile_loss(q2_pred, soft_bellmann_target)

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

        # PER priority: average of per-sample losses from both critics
        # This is consistent with the actual QR loss being optimized, unlike
        # the previous element-wise MAE which ignored the cross-product structure.
        td_errors = ((per_sample_loss_1.detach() + per_sample_loss_2.detach()) / 2).unsqueeze(-1)  # [batch, 1]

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
        # Compute next actions and log probabilities
        next_actions, log_prob_next_actions = self._soft_policy_evaluation(next_states)

        # Compute target quantile values: each [batch, num_quantiles]
        target_q1, target_q2 = self._compute_target_q_values(next_states, next_actions)

        # Select the more pessimistic target network (lower mean Q) per sample,
        # and use ALL its quantiles. Element-wise min would mix quantiles from
        # both networks, destroying the distributional structure and creating
        # a systematically downward-biased target that collapses Q-values.
        mean_q1 = target_q1.mean(dim=-1, keepdim=True)  # [batch, 1]
        mean_q2 = target_q2.mean(dim=-1, keepdim=True)  # [batch, 1]
        use_q1 = (mean_q1 <= mean_q2).expand_as(target_q1)  # [batch, num_quantiles]
        q_target = torch.where(use_q1, target_q1, target_q2)

        # Per-quantile soft Bellman target: [batch, num_quantiles]
        # .detach() is defensive — all inputs are already gradient-free, but this
        # guarantees no future refactor can accidentally leak gradients into the
        # critic loss through the target.
        soft_bellmann_target = self._compute_soft_bellmann_target(rewards, dones, q_target, log_prob_next_actions).detach()

        # Update critic networks and get PER priorities from the actual QR loss
        loss_q1, loss_q2, td_errors = self._update_critic_networks(states, actions, soft_bellmann_target, weights)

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
        }, td_errors.cpu().numpy()
