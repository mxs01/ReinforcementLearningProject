"""
@fileoverview: Utility functions for opponent agents.
"""

from utils.constants import OPPONENTS_MODEL_DIR
import os
import gymnasium as gym


import opponents.base  # noqa: F401


def load_opponent_model(model_filename: str, apply_custom_opponent: bool) -> gym.Env:
    """Load a opponent openai gym model

    Args:
            model_filename (str): Filename of the trained model
            apply_custom_opponent (bool): flag to apply custom trained opponent

    Raises:
            FileNotFoundError: If the opponent model file is not found.

    Returns:
            gym.Env: Hockey environment with the specified opponent.
    """
    if apply_custom_opponent:
        path = os.path.join(OPPONENTS_MODEL_DIR, model_filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Opponent model file not found at path: {path}")
        return gym.make("HockeyEnv-TrainedOpponent", disable_env_checker=True, model_path=path)

    else:
        return gym.make("Hockey-One-v0", disable_env_checker=True, weak_opponent=False)
