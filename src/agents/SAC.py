"""
@author: Max Schnitt
@fileoverview: This module contains the training logic and the arguments parser for the training script.
"""

from typing import Optional
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.base import AbstractActorCriticAgent
from agents.registry import register_rl_agent
from configs import SACAgentConfig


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


class SoftQNetwork(torch.nn.Module):
    def __init__(self, state_dim: np.ndarray, action_dim: np.ndarray, hidden_sizes: list[int]) -> None:
        """Implementation of a SoftQNetwork used as a Critic in SAC v2

        Args:
            state_dim (np.ndarray): State dimension of the environment
            action_dim (np.ndarray): Continuous action dimension of the environment
            hidden_sizes (list[int]): List of hidden layer sizes.
        """

        super(SoftQNetwork, self).__init__()

        layers = []
        prev_size = state_dim[0] + action_dim[0]
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_size, h))
            layers.append(nn.ReLU())
            prev_size = h
        layers.append(nn.Linear(prev_size, 1))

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


@register_rl_agent("SAC")
class SACAgent(AbstractActorCriticAgent):
    def __init__(self, agent_config: SACAgentConfig, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Constructor for an SAC Agent

        Args:
            agent_config (SACAgentConfig): configuration of the agent itself
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
        """
        super().__init__(agent_config=agent_config, state_dim=state_dim,
                         action_dim=action_dim, train_env=train_env, eval_env=eval_env)

        # TODO: Remove this check once SACAgentConfig is refactored to have hidden_sizes as a required field
        if not agent_config.hidden_sizes:
            raise ValueError(
                "hidden_sizes must be specified in the agent_config for DistributionalSAC.")

        hidden_sizes = agent_config.hidden_sizes

        # fill the registry with the networks and their optimizers
        self._register_component("policy", ActorNetwork, action_dim,
                                 state_dim, agent_config.policy_lr, hidden_sizes=hidden_sizes)
        self._register_component("soft_qnet_1", SoftQNetwork, action_dim,
                                 state_dim, agent_config.critic_lr, hidden_sizes=hidden_sizes)
        self._register_component("soft_qnet_2", SoftQNetwork, action_dim,
                                 state_dim, agent_config.critic_lr, hidden_sizes=hidden_sizes)
        self._register_component(
            "target_soft_qnet_1", SoftQNetwork, action_dim, state_dim, hidden_sizes=hidden_sizes)
        self._register_component(
            "target_soft_qnet_2", SoftQNetwork, action_dim, state_dim, hidden_sizes=hidden_sizes)

        # temperature (alpha) handling
        self._init_alpha(action_dim)

        # Synchronize target networks with online networks at initialization
        self._initialize_target_networks()

        # Initialize learning rate warmup schedulers for all optimizers
        self._init_lr_schedulers()

    def _init_alpha(self, action_dim: tuple) -> None:
        """Initialize temperature (alpha) for entropy-regularized policy optimization.

        Sets up:
        - target_entropy: Target entropy for the policy (default: -0.5 * action_dim)
        - log_alpha: Learnable log temperature parameter (if auto_alpha=True)
        - alpha_optimizer: Adam optimizer for log_alpha (if auto_alpha=True)

        Args:
            action_dim: Action dimension tuple, used to compute default target entropy.
        """
        # Default target entropy: -0.5 * action_dim (standard SAC heuristic).
        # The full convention is -action_dim but -0.5*dim is a common relaxation
        # for environments where fully deterministic policies are not needed.
        self.target_entropy = torch.tensor(
            self.agent_config.target_entropy if self.agent_config.target_entropy is not None else -0.5 * float(action_dim[0]),
            device=self.device,
        )
        if self.agent_config.auto_alpha:
            init_log_alpha = float(np.log(self.agent_config.alpha_init))
            self.log_alpha = torch.tensor(
                init_log_alpha, dtype=torch.float32, device=self.device, requires_grad=True)
            self.alpha_optimizer = torch.optim.Adam(
                [self.log_alpha], lr=self.agent_config.alpha_lr)
        else:
            self.log_alpha = None
            self.alpha_optimizer = None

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

    def _current_alpha(self) -> torch.Tensor:
        """Getter for the current alpha value

        Returns:
            torch.Tensor: current alpha value.
        """
        if self.agent_config.auto_alpha and self.log_alpha is not None:
            return self.log_alpha.exp()
        return torch.tensor(self.agent_config.alpha, device=self.device)

    def get_entropy_diagnostics(self) -> dict:
        """Return current entropy-related diagnostics for eval logging.

        Returns:
            dict: Keys include alpha, log_alpha, target_entropy.
        """
        diag = {
            "alpha": self._current_alpha().item(),
            "target_entropy": self.target_entropy.item(),
        }
        if self.log_alpha is not None:
            diag["log_alpha"] = self.log_alpha.item()
        return diag

    def _select_action_train(self, state: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Sampler to be called during training (reparametrization for gradient flow)

        Args:
            state (np.ndarray): current state

        Returns:
            tuple[torch.Tensor, torch.Tensor]: action and its log probability
        """

        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)

        mu, sigma = self._compute_mu_sigma(state=state)

        # reparametrization trick
        dist = torch.distributions.Normal(mu, sigma)
        z = dist.rsample()
        # squash the action to be in the range [-1, 1] as described in the SAC paper.
        action = torch.tanh(z)

        log_prob = dist.log_prob(z)
        # Squashing correction for tanh: log(1 - tanh(z)^2)
        log_prob -= torch.log(1 - action.pow(2) + self.agent_config.epsilon)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob

    def _select_action_eval(self, state: np.ndarray) -> torch.Tensor:
        """Select a deterministic action for evaluation using the policy mean.

        Args:
            state (np.ndarray): current state

        Returns:
            torch.Tensor: deterministic action (tanh of mean)
        """
        # transform state to tensor and add batch dimension
        state_tensor = torch.tensor(
            state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            mu, _ = self._compute_mu_sigma(state_tensor)
            action = torch.tanh(mu)
        return action.squeeze(0)

    def _soft_policy_evaluation(self, next_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the next actions and their log probabilities for a batch of next states

        Args:
            next_states (torch.Tensor): batch of next states

        Returns:
            tuple[torch.Tensor, torch.Tensor]: next actions and their log probabilities
        """
        with torch.no_grad():
            next_actions, log_prob_next_actions = self._select_action_train(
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
            target_q1 = self.networks["target_soft_qnet_1"](
                next_states, next_actions)
            target_q2 = self.networks["target_soft_qnet_2"](
                next_states, next_actions)
        return target_q1, target_q2

    def _update_policy_network(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Policy network update step

        Args:
            states (torch.Tensor): batch of current states

        Returns:
            tuple[torch.Tensor, torch.Tensor]: policy network loss, log_prob_action for alpha update
        """
        action, log_prob_action = self._select_action_train(states)

        q_min = torch.min(self.networks["soft_qnet_1"](
            states, action), self.networks["soft_qnet_2"](states, action))

        alpha = self._current_alpha().detach()
        loss = (alpha * log_prob_action - q_min).mean()

        self.optimizers["policy"].zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.networks["policy"].parameters(), max_norm=self.agent_config.grad_clip_norm)
        self.optimizers["policy"].step()
        return loss, log_prob_action.detach()

    def _update_critic_networks(
        self, states: torch.Tensor, actions: torch.Tensor, soft_bellmann_target: torch.Tensor, weights: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        if weights is None:
            loss_q1 = F.mse_loss(q_1_pred, soft_bellmann_target)
            loss_q2 = F.mse_loss(q_2_pred, soft_bellmann_target)
        else:
            loss_q1 = (weights * F.mse_loss(q_1_pred,
                       soft_bellmann_target, reduction="none")).mean()
            loss_q2 = (weights * F.mse_loss(q_2_pred,
                       soft_bellmann_target, reduction="none")).mean()

        # optimize soft q network 1
        self.optimizers["soft_qnet_1"].zero_grad()
        loss_q1.backward()
        torch.nn.utils.clip_grad_norm_(self.networks["soft_qnet_1"].parameters(
        ), max_norm=self.agent_config.grad_clip_norm)
        self.optimizers["soft_qnet_1"].step()

        # optimize soft q network 2
        self.optimizers["soft_qnet_2"].zero_grad()
        loss_q2.backward()
        torch.nn.utils.clip_grad_norm_(self.networks["soft_qnet_2"].parameters(
        ), max_norm=self.agent_config.grad_clip_norm)
        self.optimizers["soft_qnet_2"].step()

        return loss_q1, loss_q2

    def _compute_soft_bellmann_target(self, rewards: torch.Tensor, dones: torch.Tensor, min_q_target: torch.Tensor, log_prob_next_actions: torch.Tensor) -> torch.Tensor:
        """Compute the soft bellmann target for a batch of transitions with alpha scaling. 

        Args:
            rewards (torch.Tensor): batch of rewards
            dones (torch.Tensor): batch of done flags
            min_q_target (torch.Tensor): minimum q values for next states
            log_prob_next_actions (torch.Tensor): log probabilities of next actions

        Returns:
            torch.Tensor: soft bellmann targets for the current batch
        """
        alpha = self._current_alpha().detach()
        v_tilde = min_q_target - alpha * log_prob_next_actions
        return self._compute_bellmann_target(rewards=rewards, dones=dones, next_q_values=v_tilde)

    def _update_alpha(self, log_prob_actions: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Gradient update step for the entropy temperature alpha. If auto_alpha is disabled, this function returns None for the loss and the fixed alpha value.

        Args:
            log_prob_actions (torch.Tensor): log probabilities of the actions taken by the current policy for the current batch of states

        Returns:
            tuple[torch.Tensor | None, torch.Tensor]: alpha loss (None if auto_alpha is disabled) and current alpha value
        """
        alpha = self._current_alpha()
        # if auto alpha scaling is disabled, return None for the loss and the fixed alpha value
        if not self.agent_config.auto_alpha:
            return None, alpha

        alpha_loss = -(self.log_alpha * (log_prob_actions +
                       self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        # Clamp log_alpha to prevent irreversible alpha collapse or explosion
        # Bounds alpha to [exp(-5), exp(2)] = [0.0067, 7.39]
        # A wide range lets the alpha optimizer find the right temperature;
        # the previous floor of exp(-1.5)=0.223 was too tight and caused alpha
        # to pin at the floor for the entire run, disabling entropy tuning.
        with torch.no_grad():
            self.log_alpha.data.clamp_(min=-5.0, max=2.0)
        return alpha_loss, self._current_alpha()

    def _train(
        self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor, weights: torch.Tensor = None
    ) -> tuple[dict, np.ndarray]:
        """Training loop of the SAC v2 Network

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

        # compute TD-errors BEFORE updating the critic, so PER priorities
        # reflect the prediction error the network actually trained on
        with torch.no_grad():
            td_errors = (
                (
                    (
                        torch.abs(self.networks["soft_qnet_1"](
                            states, actions) - soft_bellmann_target)
                        + torch.abs(self.networks["soft_qnet_2"](states, actions) - soft_bellmann_target)
                    )
                    / 2
                )
                .detach()
                .cpu()
                .numpy()
            )

        # update the critic networks
        loss_q1, loss_q2 = self._update_critic_networks(
            states, actions, soft_bellmann_target, weights)

        # update the policy network
        loss_p, log_prob_action = self._update_policy_network(states)

        # update entropy temperature (alpha) using log probs from current states
        alpha_loss, alpha = self._update_alpha(log_prob_action)

        # update the target networks
        self._update_target_networks()

        # compute diagnostics for W&B logging, therefore detach log_prob_action and alpha from the graph to avoid memory leaks in the logs
        with torch.no_grad():
            avg_entropy = -log_prob_action.mean().item()
            avg_q_value = q_target.mean().item()
            alpha_value = alpha.item() if isinstance(alpha, torch.Tensor) else float(alpha)
            alpha_loss_value = alpha_loss.item() if alpha_loss is not None else 0.0

        return {
            "loss_q1": loss_q1.item(),
            "loss_q2": loss_q2.item(),
            "loss_policy": loss_p.item(),
            "avg_entropy": avg_entropy,
            "avg_q_value": avg_q_value,
            "alpha": alpha_value,
            "alpha_loss": alpha_loss_value,
            "loss": (loss_q1 + loss_q2 + loss_p).item(),
        }, td_errors
