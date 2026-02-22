"""
@author: Selina Mail
@fileoverview: This module contains the training logic and the arguments parser for the training script with an A_TD3 agent. Implements the A-TD3 algorithm as proposed in 'A-TD3: An Adaptive Asynchronous Twin Delayed Deep Deterministic for Continuous Action Spaces' by Wu et al.
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from agents.TD3 import TD3Agent
from configs.agents import TD3AgentConfig
import logging
import wandb
import math
from agents import register_rl_agent


def _truncate_weights(ratio: float, param1: float, param2: float) -> float:
    """Truncate the weights."""
    if not math.isfinite(ratio) or ratio <= 0:
        return 1.0
    if ratio < 1:
        return max(param1, float(ratio))
    return min(2.0 / (1.0 + math.exp(-ratio / 2.0)), param2)


@register_rl_agent("A_TD3")
class ATD3Agent(TD3Agent):
    def __init__(
        self,
        agent_config: TD3AgentConfig,
        state_dim: tuple,
        action_dim: tuple,
        train_env: gym.Env,
        eval_env: gym.Env,
        global_network: TD3Agent = None,
        logging_enabled: bool = False,
    ) -> None:
        super().__init__(agent_config, state_dim, action_dim, train_env, eval_env)
        """Constructor for an A-TD3 Agent

        Args:
            agent_config (TD3AgentConfig): configuration of the agent itself
            state_dim (tuple): dimension of the state space
            action_dim (tuple): dimension of the action space
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
            global_network (Optional[TD3Agent]): reference to shared global network
            logging_enabled (bool): whether to log training metrics to W&B
        """
        self.global_network = global_network
        self.logging_enabled = logging_enabled  # only log one worker

        # check if agent use adaptive weights for actor
        self._adaptive_weights_actor = bool(
            self.agent_config.adaptive_weights_actor)
        if self._adaptive_weights_actor:
            self._reward_actor: float = 0.0
            self._reward_actor_idx: int = 0

        # check if agent use adaptive weights for critic
        self._adaptive_weights_critic = bool(
            self.agent_config.adaptive_weights_actor)
        if self._adaptive_weights_critic:
            self._tderror_critic_1: float = 0.0
            self._tderror_critic_2: float = 0.0
            self._tderror_critic_idx: int = 0

    def _push_to_global(self, netw: str) -> None:
        """Push local network parameters to the global network, do a global optimization step, and update local network with global one

        Args:
            netw (str): name of the network to push
        """
        if self.global_network is None:
            self.optimizers[netw].step()  # do local step
            return
        else:
            for local_params, global_params in zip(self.networks[netw].parameters(), self.global_network.networks[netw].parameters()):
                if local_params.grad is not None:
                    global_params._grad = local_params.grad.clone().to(
                        global_params.device)  # copy local gradients in global one

            self.global_network.optimizers[netw].step()  # do global step

            with torch.no_grad():
                # update local network with global one
                self.networks[netw].load_state_dict(
                    self.global_network.networks[netw].state_dict())

    def _update_reward_actor(self, R_t: float) -> None:
        """Update the global weighted average reward value of the actor.

        Args:
            R_t (float): reward value at time t
        """
        beta = self.agent_config.smoothing_coeff_beta_actor
        self._reward_actor = beta * self._reward_actor + (1.0 - beta) * R_t
        self._reward_actor_idx += 1

    def _compute_adaptive_actor_weight(self, R_t: float) -> float:
        """Return the adaptive actor weights.

        Args:
            R_t (float): reward value at t

        Returns:
            float: adaptive weights for actor update
        """
        if self._reward_actor_idx == 0:
            return 1.0
        correction_bias = 1.0 - \
            (self.agent_config.smoothing_coeff_beta_actor**self._reward_actor_idx)
        if correction_bias <= 0:
            return 1.0
        R_n = self._reward_actor / correction_bias

        if math.isfinite(R_n) and R_n != 0:
            ratio = R_t / R_n
        else:
            ratio = 1.0

        return _truncate_weights(ratio, self.agent_config.actor_weight_xi1, self.agent_config.actor_weight_xi2)

    def _update_tderrors_critics(self, L_t1: float, L_t2: float) -> None:
        """Update the TD errors for both critics.

        Args:
            L_t1 (float): TD error for critic 1 at t
            L_t2 (float): TD error for critic 2 at t
        """
        self._tderror_critic_1 = self.agent_config.smoothing_coeff_beta_critic * \
            self._tderror_critic_1 + \
            (1.0 - self.agent_config.smoothing_coeff_beta_critic) * L_t1
        self._tderror_critic_2 = self.agent_config.smoothing_coeff_beta_critic * \
            self._tderror_critic_2 + \
            (1.0 - self.agent_config.smoothing_coeff_beta_critic) * L_t2
        self._tderror_critic_idx += 1

    def _compute_adaptive_critics_weight(self, L_t1: float, L_t2: float) -> tuple[float, float]:
        """Return the adaptive weights for both critics.

        Args:
            L_t1 (float): TD error for critic 1 at t
            L_t2 (float): TD error for critic 2 at t

        Returns:
            tuple[float, float]: adaptive weights for critic 1 and critic 2 updates
        """
        if self._tderror_critic_idx == 0:
            return 1.0, 1.0
        correction_bias = 1.0 - \
            (self.agent_config.smoothing_coeff_beta_critic**self._tderror_critic_idx)
        if correction_bias <= 0:
            return 1.0, 1.0
        L_t_1 = self._tderror_critic_1 / correction_bias
        L_t_2 = self._tderror_critic_2 / correction_bias
        if math.isfinite(L_t_1) and L_t_1 != 0:
            ratio_L_t_1 = L_t1 / L_t_1
        else:
            ratio_L_t_1 = 1.0
        if math.isfinite(L_t_2) and L_t_2 != 0:
            ratio_L_t_2 = L_t2 / L_t_2
        else:
            ratio_L_t_2 = 1.0

        return _truncate_weights(ratio_L_t_1, self.agent_config.critic_weight_eta1, self.agent_config.critic_weight_eta2), _truncate_weights(
            ratio_L_t_2, self.agent_config.critic_weight_eta1, self.agent_config.critic_weight_eta2
        )

    def _update_policy_network(self, states: torch.Tensor, weights_actor: float = 1.0) -> torch.Tensor:
        """Policy network update step.

        Args:
            states (torch.Tensor): batch of current states
            weights_actor (float): optional weights for actor loss.

        Returns:
            torch.Tensor: policy network loss
        """
        q = self.networks["critic_1"](states, self.networks["policy"](states))
        # if no adaptive actor weighting, then we just multiply by 1
        loss = -(weights_actor * q.mean())
        self.optimizers["policy"].zero_grad()
        loss.backward()
        self._push_to_global("policy")
        return loss

    def _update_critic_networks(
        self, states: torch.Tensor, actions: torch.Tensor, bellmann_target: torch.Tensor, weights: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor, float | None, float | None]:
        """Update the two critic networks.

        Args:
            states (torch.Tensor): batch of current states
            actions (torch.Tensor): batch of current actions
            bellmann_target (torch.Tensor): batch of bellmann targets
            weights (torch.Tensor, optional): importance sampling weights for prioritized experience replay

        Returns:
            tuple[torch.Tensor, torch.Tensor, float|None, float|None]: loss_q1, loss_q2, weights_critic_1, weights_critic_2.
        """
        q_1_pred = self.networks["critic_1"](states, actions)
        q_2_pred = self.networks["critic_2"](states, actions)
        with torch.no_grad():
            L_t1 = torch.abs(q_1_pred - bellmann_target).mean().item()
            L_t2 = torch.abs(q_2_pred - bellmann_target).mean().item()

        weights_critic_1 = 1.0
        weights_critic_2 = 1.0
        if self._adaptive_weights_critic:
            weights_critic_1, weights_critic_2 = self._compute_adaptive_critics_weight(
                L_t1, L_t2)
            self._update_tderrors_critics(L_t1, L_t2)

        if weights is None:
            loss_q1 = F.mse_loss(q_1_pred, bellmann_target)
            loss_q2 = F.mse_loss(q_2_pred, bellmann_target)
        else:
            loss_q1 = (weights * F.mse_loss(q_1_pred,
                       bellmann_target, reduction="none")).mean()
            loss_q2 = (weights * F.mse_loss(q_2_pred,
                       bellmann_target, reduction="none")).mean()

        loss_q1 = weights_critic_1 * loss_q1
        loss_q2 = weights_critic_2 * loss_q2

        self.optimizers["critic_1"].zero_grad()
        loss_q1.backward()
        self._push_to_global("critic_1")
        self.optimizers["critic_2"].zero_grad()
        loss_q2.backward()
        self._push_to_global("critic_2")

        weights_critic_1 = weights_critic_1 if self._adaptive_weights_critic else None
        weights_critic_2 = weights_critic_2 if self._adaptive_weights_critic else None
        return loss_q1, loss_q2, weights_critic_1, weights_critic_2

    def _update_global_target_network(self) -> None:
        """Update the target networks from the global network with soft updates"""
        if self.global_network is not None:
            networks = [("target_policy", "policy"), ("target_critic_1",
                                                      "critic_1"), ("target_critic_2", "critic_2")]
            for target_netw, global_netw in networks:
                with torch.no_grad():
                    for local_params, global_params in zip(self.networks[target_netw].parameters(), self.global_network.networks[global_netw].parameters()):
                        local_params.data.copy_(self.agent_config.tau * global_params.data + (
                            1 - self.agent_config.tau) * local_params.data)  # soft update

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
            noise = (torch.randn_like(actions) * self.agent_config.policy_noise).clamp(
                -self.agent_config.noise_clip, self.agent_config.noise_clip)
            # RescaleAction wrapper rescales to [-1, 1]
            next_actions = (self.networks["target_policy"](
                next_states) + noise).clamp(-1, 1)

            # clipped double q-learning
            target_q1 = self.networks["target_critic_1"](
                next_states, next_actions)
            target_q2 = self.networks["target_critic_2"](
                next_states, next_actions)
            target_q_min = torch.min(target_q1, target_q2)

            # compute bellmann target with min of the two target q networks
            bellmann_target = self._compute_bellmann_target(
                rewards, dones, target_q_min)
            avg_q_value = target_q_min.mean().item()

        # update the critic networks
        loss_q1, loss_q2, weights_critic_1, weights_critic_2 = self._update_critic_networks(
            states, actions, bellmann_target, weights=weights)

        if self._adaptive_weights_actor:
            self._update_reward_actor(rewards.mean().item())

        metrics = {
            "loss_q1": loss_q1.item(),
            "loss_q2": loss_q2.item(),
            "avg_q_value": avg_q_value,
        }
        if weights_critic_2 is not None and weights_critic_2 is not None:
            metrics["critic_weights_1"] = weights_critic_2
            metrics["critic_weights_2"] = weights_critic_1

        with torch.no_grad():
            td_errors = torch.abs(self.networks["critic_1"](
                states, actions) - bellmann_target).detach().cpu().numpy()

        # delayed update of the policy and target network
        if self.count % self.agent_config.update_frequency == 0:
            if self._adaptive_weights_actor:
                weights_actor = self._compute_adaptive_actor_weight(
                    rewards.mean().item())
                metrics["actor_weights"] = weights_actor
            else:
                weights_actor = 1.0
            loss_p = self._update_policy_network(
                states, weights_actor=weights_actor)
            self._update_target_networks()
            metrics["loss_policy"] = loss_p.item()
            metrics["loss"] = (loss_q1 + loss_q2 + loss_p).item()
        else:
            metrics["loss"] = (loss_q1 + loss_q2).item()

        return metrics, td_errors

    def training_step(self, batch: np.ndarray, step: int, weights: torch.Tensor = None) -> tuple[float, np.ndarray]:
        """Wrapper to ensure consistent W&B logging

        Args:
            batch (np.ndarray): Sampled batch of experiences.
            step (int): current step in training loop

        Returns:
            float: loss value
        """

        # check if the network is setup properly
        self._sanity_check_networks()

        self._set_model_to_train()

        # simple guard to check for empty batches
        if batch is None or len(batch) == 0:
            logging.warning("Received empty batch for training.")
            return 0.0

        if weights is not None:
            weights = weights.to(self.device)

        states = batch[0]
        actions = batch[1]
        rewards = batch[2]
        next_states = batch[3]
        dones = batch[4]
        states = torch.tensor(
            np.vstack(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(
            np.vstack(actions), dtype=torch.float32, device=self.device)
        rewards = torch.tensor(
            np.vstack(rewards), dtype=torch.float32, device=self.device)
        next_states = torch.tensor(
            np.vstack(next_states), dtype=torch.float32, device=self.device)
        dones = torch.tensor(
            np.vstack(dones), dtype=torch.float32, device=self.device)

        training_metrics, td_errors = self._train(
            states=states, actions=actions, rewards=rewards, next_states=next_states, dones=dones, weights=weights)

        if "loss" not in training_metrics:
            raise KeyError(
                "Training metrics must include 'loss' key for logging.")

        # log metrics to W&B with train prefix.
        metrics = {f"train/{key}": value for key,
                   value in training_metrics.items()}

        logging.info(f"\n \nTraining Metrics at step {step}:")
        for key, value in metrics.items():
            logging.info(f"{key:<20}: {value:>8.2f}")
        if self.logging_enabled:
            wandb.log(metrics, step=step)
        return training_metrics["loss"], td_errors
