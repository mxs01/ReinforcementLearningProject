"""
@fileoverview Utility functions for reinforcement learning project.
"""

import numpy as np


def compute_running_mean(rewards: np.ndarray, window_size: int) -> np.ndarray:
    """Running mean implementation

    Args:
            x (np.ndarray): rewards array
            window_size (int): window size

    Returns:
            np.ndarray: running mean array
    """
    if len(rewards) < window_size:
        return np.array(np.mean(rewards))
    cumsum = np.cumsum(np.insert(rewards, 0, 0))
    return (cumsum[window_size:] - cumsum[:-window_size]) / float(window_size)
