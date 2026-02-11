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

from configs.agents import PL_TD3AgentConfig

class LinearScheduler:
    def __init__(self, start_value, end_value, duration):
        self.start_value = start_value
        self.end_value = end_value
        self.duration = duration
        self.current_step = 0

    def get_value(self):
        # Linearly interpolate between start and end over the duration
        fraction = min(self.current_step / self.duration, 1.0)
        value = self.start_value + fraction * (self.end_value - self.start_value)
        self.current_step += 1
        return value

class OUNoise:
    def __init__(self, action_dimension, mu=0.0, theta=0.15, sigma=0.2):
        """
        mu: The mean the noise returns to (usually 0)
        theta: How fast the noise returns to the mean
        sigma: The volatility/scale of the noise
        """
        self.action_dim = action_dimension
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(self.action_dim) * self.mu
        self.reset()

    def reset(self):
        """Reset the internal state to mu."""
        self.state = np.ones(self.action_dim) * self.mu

    def sample(self):
        """Update the internal state and return it as noise."""
        x = self.state
        # The OU math: dx = theta * (mu - x) * dt + sigma * dW
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(len(x))
        self.state = x + dx
        return self.state

# todo: update comments
class ActorNetwork(nn.Module):
    def __init__(self, state_dim: tuple, action_dim: tuple, hidden_size: int = 256) -> None:
        """Implementation of an Actor Network as descibed in Addressing Function Approximation Error in Actor-Critic Methods (Fujimoto et al., 2018)

        Args:
            state_dim (np.ndarray): State dimension of the environment
            action_dim (np.ndarray): Continuous action dimension of the environment

        """
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim[0], hidden_size)
        self.norm = nn.LayerNorm(hidden_size) # normalization to improve training
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)
        self.fc2 = nn.Linear(hidden_size, action_dim[0])
        self.tanh = nn.Tanh()
        
        # self.layer_norm = nn.LayerNorm(state_dim[0])
        # self.lstm = nn.LSTM(input_size=state_dim[0], hidden_size=hidden_size, batch_first=True)
        # self.fc = nn.Sequential(
        #     nn.Linear(hidden_size, 300),
        #     nn.ReLU(),
        #     nn.Linear(300, action_dim[0]),
        #     nn.Tanh(),
        # )

    def forward(self, x: torch.Tensor, hidden=None):
        """Forward pass.

        Args:
            states (torch.Tensor): input states

        Returns:
            torch.Tensor: todo
        """
        # if x.dim() == 2:
        #     x = x.unsqueeze(1)
        # x = self.layer_norm(x)
        # x, hidden = self.lstm(x, hidden)
        # x = x[:, -1, :]  # take the output of the last time step
        # return self.fc(x), hidden
        
        # if x.dim() == 2:
        #     x = x.unsqueeze(1)

        x = self.relu(self.norm(self.fc1(x)))
        # x = self.relu(self.fc1(x))
        x, hidden = self.lstm(x, hidden)
        
        x = x[:, -1:, :]  # take the output of the last time step
        x = self.fc2(x)
        x = self.tanh(x)
        return x, hidden


class CriticNetwork(torch.nn.Module):
    def __init__(self, state_dim: tuple, action_dim: tuple, hidden_size: int = 256) -> None:
        """Implementation of a Critic Network as descibed in Addressing Function Approximation Error in Actor-Critic Methods (Fujimoto et al., 2018)

        Args:
            state_dim (np.ndarray): State dimension of the environment
            action_dim (np.ndarray): Continuous action dimension of the environment

        """
        super(CriticNetwork, self).__init__()
        # self.layer_norm = nn.LayerNorm(state_dim[0] + action_dim[0])
        # self.lstm = nn.LSTM(input_size=state_dim[0] + action_dim[0], hidden_size=hidden_size, batch_first=True)
        # self.fc = nn.Sequential(
        #     nn.Linear(hidden_size, 300),
        #     nn.ReLU(),
        #     nn.Linear(300, 1),
        # )
        self.fc1 = nn.Linear(state_dim[0] + action_dim[0], hidden_size)
        self.norm = nn.LayerNorm(hidden_size) # normalization to improve training
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)
        self.fc2 = nn.Sequential(
            nn.Linear(hidden_size, 300),
            nn.ReLU(),
            nn.Linear(300, 1),
        )
       
    def forward(self, state: torch.Tensor, action: torch.Tensor, hidden=None):
        """Forward pass of q network

        Args:
            state (torch.Tensor): current state
            action (torch.Tensor): selected action

        Returns:
            torch.Tensor: Q-values
        """
        
        # if state.dim() == 2:
        #     state = state.unsqueeze(1)
        # if action.dim() == 2:
        #     action = action.unsqueeze(1)
            
        # max_seq_len = max(state.size(1), action.size(1))
        # if state.size(1) != max_seq_len:
        #     state = state.repeat(1, max_seq_len, 1)    
        # if action.size(1) != max_seq_len:
        #     action = action.repeat(1, max_seq_len, 1)     
        x = torch.cat([state, action], dim=-1)
        # x = self.layer_norm(x)
        # x, hidden = self.lstm(x, hidden)
        # x = x[:, -1, :]  # take the output of the last time step
        # return self.fc(x), hidden
        
        x = self.relu(self.norm(self.fc1(x)))
        # x = self.relu(self.fc1(x))
        x, hidden = self.lstm(x, hidden)
        x = x[:, -1:, :]  # take the output of the last time step
        q_val = self.fc2(x)
        return q_val, hidden


class PL_TD3Agent(AbstractActorCriticAgent):
    def __init__(self, agent_config: PL_TD3AgentConfig, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Constructor for a TD3 Agent

        Args:
            agent_config (TD3AgentConfig): configuration of the agent itself
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
        """
        super().__init__(agent_config=agent_config, state_dim=state_dim, action_dim=action_dim, train_env=train_env, eval_env=eval_env)

        self.count = 0
        self.actor_hidden = None
        self.critic_hidden_1 = None
        self.critic_hidden_2 = None
        
        self.ou_noise = OUNoise(
            action_dimension=4, 
            sigma=self.agent_config.exploration_noise 
        )
        
        self.noise_scheduler = LinearScheduler(
            start_value=agent_config.exploration_noise, # e.g., 0.4
            end_value=0.02, 
            duration=1000000 
        )
        
        # Epsilon-greedy scheduler for occasional "random jumps"
        self.eps_scheduler = LinearScheduler(
            start_value=0.2, 
            end_value=0.05, 
            duration=1000000
        )
        
        # fill the registry with the networks and their optimizers
        self._register_component("policy", ActorNetwork, action_dim, state_dim, agent_config.policy_lr)
        self._register_component("target_policy", ActorNetwork, action_dim, state_dim)
        self._register_component("critic_1", CriticNetwork, action_dim, state_dim, agent_config.critic_lr)
        self._register_component("critic_2", CriticNetwork, action_dim, state_dim, agent_config.critic_lr)
        self._register_component("target_critic_1", CriticNetwork, action_dim, state_dim)
        self._register_component("target_critic_2", CriticNetwork, action_dim, state_dim)

    def _select_action_train(self, state: np.ndarray) -> tuple[torch.Tensor, None]:
        """Select an action using the deterministic policy with exploration noise.

        Args:
            state (np.ndarray): current state

        Returns:
            tuple[torch.Tensor, torch.Tensor]: action and its log probability
        """
        
        current_eps = self.eps_scheduler.get_value()
        current_sigma = self.noise_scheduler.get_value()
        self.ou_noise.sigma = current_sigma
        
        # 2. Epsilon-Greedy "Jump"
        # Logic: With probability epsilon, act totally randomly
        if np.random.random() < current_eps:
            # Return a random action between -1 and 1 for all 4 dimensions
            return np.random.uniform(-1, 1, size=(4,)), None
        
        # here old        
        
        state = torch.tensor(state, dtype=torch.float32, device=self.device)
        state_t = state.unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            action, self.actor_hidden = self.networks["policy"](state_t, self.actor_hidden)

        action = action.squeeze()  # remove batch dimension for action selection
        # exploration noise
        #noise = torch.randn_like(action) * self.agent_config.exploration_noise
        # noise = torch.randn_like(action) * current_sigma
        # action = action + noise
        # action = action.clamp(-1, 1)  # RescaleAction wrapper rescales to [-1, 1]

        # return action, None  # deterministic action but using the actor critic agent interface
        
        # 2. Add OU Noise instead of random Gaussian
        action = action.flatten().cpu().numpy()
        noise = self.ou_noise.sample()
        action = np.clip(action + noise, -1, 1)
        
        return action, None

    def _select_action_eval(self, state: np.ndarray) -> torch.Tensor:
        """Select the deterministic action.

        Args:
            state (np.ndarray): current state

        Returns:
            np.ndarray: selected action
        """
        state = torch.tensor(state, dtype=torch.float32, device=self.device)
        state_t = state.unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            action, self.actor_hidden = self.networks["policy"](state_t, self.actor_hidden)
        action = action.clamp(-1, 1)  # RescaleAction wrapper rescales to [-1, 1]

        return action.flatten()
    
    def reset_hidden_states(self):
        self.actor_hidden = None
        self.critic_hidden_1 = None
        self.critic_hidden_2 = None
        
    # todo
    def _update_policy_network(self, states: torch.Tensor) -> torch.Tensor:
    # def _update_policy_network(self, states: torch.Tensor, buffer_actions: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Policy network update step

        Args:
            states (torch.Tensor): batch of current states

        Returns:
            #Dict[str, torch.Tensor]: policy loss, bc loss, policy difference
            torch.Tensor: policy network loss
        """
        # todo
        # actions = self.networks["policy"](states)
        # q_vals = self.networks["critic_1"](states, actions)
        
        # # Calculate behavior cloning loss
        # loss_bc = F.mse_loss(actions, buffer_actions)
        
        # with torch.no_grad():
        #     old_actions = self.networks["target_policy"](states)

        # # Trust Region Penalty
        # policy_diff = torch.norm(actions - old_actions, p=2, dim=-1).mean()
        # # Calculate ppo loss
        # loss_trust_region = torch.clamp(policy_diff - self.agent_config.eps_ppo, min=0.0)
        
        # alpha = self.agent_config.alpha_bc /q_vals.abs().mean().detach()
        
        # loss = - alpha * q_vals.mean() + loss_bc + loss_trust_region
        
        actions_pred, _ = self.networks["policy"](states)
        q_vals, _ = self.networks["critic_1"](states, actions_pred)
        loss = -q_vals.mean()
        
        self.optimizers["policy"].zero_grad()
        loss.backward()
        self.optimizers["policy"].step()
        
        # return {
        #     "loss_policy": loss,
        #     "loss_bc": loss_bc.detach(),
        #     "trust_region_diff": policy_diff.detach()
        # }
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
        q_1_pred, _ = self.networks["critic_1"](states, actions)
        q_2_pred, _ = self.networks["critic_2"](states, actions)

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
        
        # Add dimension for lstm layers
        states = states.unsqueeze(1)
        actions = actions.unsqueeze(1)
        next_states = next_states.unsqueeze(1)

        with torch.no_grad():
            # target policy smoothing
            noise = (torch.randn_like(actions) * self.agent_config.policy_noise).clamp(-self.agent_config.noise_clip, self.agent_config.noise_clip)
            next_actions, _ = self.networks["target_policy"](next_states)  
            # next_actions = next_actions.unsqueeze(1)
            smoothed_next_actions = (next_actions + noise).clamp(-1, 1)# RescaleAction wrapper rescales to [-1, 1]
            # smoothed_next_actions = smoothed_next_actions.unsqueeze(1)
            
            # next_actions_seq = smoothed_next_actions.repeat(1, next_states.size(1), 1)

            # clipped double q-learning
            target_q1, _ = self.networks["target_critic_1"](next_states, smoothed_next_actions)
            target_q2, _ = self.networks["target_critic_2"](next_states, smoothed_next_actions)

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
            td_errors = torch.abs(target_q1 - bellmann_target).detach().cpu().numpy()

        # delayed update of the policy and target network
        if self.count % self.agent_config.update_frequency == 0:
            loss_p = self._update_policy_network(states)
            self._update_target_networks()

            metrics["loss_policy"] = loss_p.item()
            metrics["loss"] = (loss_q1 + loss_q2 + loss_p).item()
        else:
            metrics["loss"] = (loss_q1 + loss_q2).item()

        return metrics, td_errors
