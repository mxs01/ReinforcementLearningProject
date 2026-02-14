"""
@author: Selina Mail
@fileoverview: This module contains the training logic and the arguments parser for the training script.
"""
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict
from agents.TD3 import TD3Agent
from configs.agents import TD3AgentConfig
import logging
import wandb

# --- Asynchronous ATD3 Agent ---

class ATD3Agent(TD3Agent):
    def __init__(self, agent_config: TD3AgentConfig, state_dim: tuple, action_dim: tuple, 
                 train_env: gym.Env, eval_env: gym.Env, global_agent=None, logging_enabled: bool = False) -> None:
        super().__init__(agent_config, state_dim, action_dim, train_env, eval_env)
        self.global_agent = global_agent
        self.logging_enabled = logging_enabled

    def _push_gradients_and_step(self, component_name: str):
        if self.global_agent is None:
            self.optimizers[component_name].step()
            return

        local_net = self.networks[component_name]
        global_net = self.global_agent.networks[component_name]
        global_opt = self.global_agent.optimizers[component_name]

        for local_p, global_p in zip(local_net.parameters(), global_net.parameters()):
            if local_p.grad is not None:
                # FIX: Send the gradient to the global parameter's device (e.g., CUDA)
                # Instead of .cpu(), use .to(global_p.device)
                global_p._grad = local_p.grad.clone().to(global_p.device)

        # Now that grads are on the global model, step the global optimizer
        global_opt.step()
        
        # Sync back to the worker
        local_net.load_state_dict(global_net.state_dict())

    def _update_target_networks(self):
        """Steps 22-23: Target updates happen on the GLOBAL networks."""
        if self.global_agent is not None:
            # Tell the global agent to perform the soft update on its targets
            self.global_agent._update_target_networks()
            
            # Sync local targets with global targets
            for name in ["target_policy", "target_critic_1", "target_critic_2"]:
                self.networks[name].load_state_dict(self.global_agent.networks[name].state_dict())
        else:
            super()._update_target_networks()

    def _update_policy_network(self, states: torch.Tensor) -> torch.Tensor:
        loss = -self.networks["critic_1"](states, self.networks["policy"](states)).mean()
        self.optimizers["policy"].zero_grad()
        loss.backward()
        self._push_gradients_and_step("policy")
        return loss

    def _update_critic_networks(self, states, actions, bellmann_target, weights=None):
        losses = []
        for name in ["critic_1", "critic_2"]:
            q_pred = self.networks[name](states, actions)
            loss = F.mse_loss(q_pred, bellmann_target) if weights is None else \
                   (weights * F.mse_loss(q_pred, bellmann_target, reduction="none")).mean()
            
            self.optimizers[name].zero_grad()
            loss.backward()
            self._push_gradients_and_step(name)
            losses.append(loss)
        return losses[0], losses[1]

    def _train(self, states, actions, rewards, next_states, dones, weights=None):
        self.count += 1
        
        # 1. Compute Bellman Target (standard TD3)
        with torch.no_grad():
            noise = (torch.randn_like(actions) * self.agent_config.policy_noise).clamp(
                -self.agent_config.noise_clip, self.agent_config.noise_clip)
            next_actions = (self.networks["target_policy"](next_states) + noise).clamp(-1, 1)

            target_q = torch.min(
                self.networks["target_critic_1"](next_states, next_actions),
                self.networks["target_critic_2"](next_states, next_actions)
            )
            bellmann_target = self._compute_bellmann_target(rewards, dones, target_q)

        # 2. Update Critics Asynchronously
        loss_q1, loss_q2 = self._update_critic_networks(states, actions, bellmann_target, weights)

        metrics = {
            "loss_q1": loss_q1.item(),
            "loss_q2": loss_q2.item(),
            "avg_q_value": target_q.mean().item(),
        }
        # 3. Delayed Policy & Target Updates (Step 17)
        if self.count % self.agent_config.update_frequency == 0:
            loss_p = self._update_policy_network(states)
            self._update_target_networks() # Step 22-23
            metrics["loss_policy"] = loss_p.item()
            metrics["loss"] = (loss_q1 + loss_q2 + loss_p).item()
        else:
            metrics["loss"] = (loss_q1 + loss_q2).item()

        with torch.no_grad():
            td_errors = torch.abs(self.networks["critic_1"](states, actions) - bellmann_target).cpu().numpy()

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
        states = torch.tensor(np.vstack(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(np.vstack(actions), dtype=torch.float32, device=self.device)
        rewards = torch.tensor(np.vstack(rewards), dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.vstack(next_states), dtype=torch.float32, device=self.device)
        dones = torch.tensor(np.vstack(dones), dtype=torch.float32, device=self.device)

        training_metrics, td_errors = self._train(states=states, actions=actions, rewards=rewards, next_states=next_states, dones=dones, weights=weights)

        if "loss" not in training_metrics:
            raise KeyError("Training metrics must include 'loss' key for logging.")

        # log metrics to W&B with train prefix.
        metrics = {f"train/{key}": value for key, value in training_metrics.items()}

        logging.info(f"\n \nTraining Metrics at step {step}:")
        for key, value in metrics.items():
            logging.info(f"{key:<20}: {value:>8.2f}")
        if self.logging_enabled:
            wandb.log(metrics, step=step)
        return training_metrics["loss"], td_errors