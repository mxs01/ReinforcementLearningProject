"""
	@fileoverview: Utility functions for actions in the RL environment.
"""
import torch.nn as nn
import numpy as np
import random
import torch


def select_greedy_action(state: np.ndarray, policy_net: nn.Module) -> np.ndarray:
    """Select action by exploit the best current action according the policy

    Args:
            state (np.ndarray): current state
            policy_net (nn.Module): policy network to sample actions from

    Returns:
            np.ndarray: greedy action
    """
    state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)  # Add batch dimension

    with torch.no_grad():
        q_values = policy_net(state_tensor)
        greedy_action = q_values.argmax(dim=1).item()
    return greedy_action

def get_action(state: np.ndarray, policy_net: nn.Module, epsilon: float) -> np.ndarray:
    """Proxy to switch between exploitation and exploration.

    Args:
        state (np.ndarray): current state
        policy_net (nn.Module): policy network, to sample actions from
        epsilon (float): epsilon value for epsilon-greedy strategy

    Returns:
        np.ndarray: selected action
    """
    # Explore if random number is less than epsilon
    if random.random() < epsilon:
        return random.randint(0, action_size - 1)
    else:
        return select_greedy_action(state, policy_net)
