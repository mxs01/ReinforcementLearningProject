"""
@fileoverview: Wrapper for HockeyEnv's built-in BasicOpponent as an AbstractAgent.
@module: opponents.basic_opponent_wrapper
@description: Wraps the BasicOpponent from HockeyEnv so it can be used in the
              OpponentPool as a regular agent. This allows the main agent to
              play against the weak/strong BasicOpponent during league training.
"""

import numpy as np
from hockey.hockey_env import BasicOpponent

from agents.base import AbstractAgent


class BasicOpponentWrapper(AbstractAgent):
    """Wrapper that makes BasicOpponent compatible with the OpponentPool.

    This wrapper allows the built-in weak/strong BasicOpponent from HockeyEnv
    to be added to the OpponentPool and used as a training opponent.

    Note: This agent doesn't support training - only action selection.
    """

    def __init__(self, weak: bool = True, name: str = "weak") -> None:
        """Initialize BasicOpponent wrapper.

        Args:
            weak: If True, creates weak opponent; if False, creates strong opponent.
            name: Name for identification (e.g., "weak", "strong")
        """
        # Don't call super().__init__() as we don't need full agent setup
        self._opponent = BasicOpponent(weak=weak)
        self._name = name
        self._weak = weak

        # Minimal attributes needed for compatibility
        self.state_dim = (18,)
        self.action_dim = (4,)

    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = True,  # - ignored, always deterministic
    ) -> np.ndarray:
        """Select action using BasicOpponent.

        Args:
            state: Current observation (18D for keep_mode=True)
            deterministic: Ignored - BasicOpponent is always deterministic

        Returns:
            Action array (4D: fx, fy, torque, shoot)
        """
        return self._opponent.act(state)

    def _set_model_to_eval(self) -> None:
        """No-op for BasicOpponent (always in eval mode)."""
        pass

    def _set_model_to_train(self) -> None:
        """No-op for BasicOpponent (doesn't support training)."""
        pass

    def update(self, *args: object, **kwargs: object) -> dict:
        """No-op for BasicOpponent (doesn't support training).

        Returns:
            Empty dict (no training metrics)
        """
        return {}

    def _train(self, states: np.ndarray, actions: np.ndarray, rewards: np.ndarray, next_states: np.ndarray, dones: np.ndarray) -> dict:
        """No-op for BasicOpponent (doesn't support training).

        Returns:
            Empty dict (no training metrics)
        """
        return {}

    def save_checkpoint(self, *args: object, **kwargs: object) -> None:
        """No-op for BasicOpponent (nothing to save)."""
        pass

    def load_checkpoint(self, *args: object, **kwargs: object) -> None:
        """No-op for BasicOpponent (nothing to load)."""
        pass

    def __repr__(self) -> str:
        return f"BasicOpponentWrapper(name='{self._name}', weak={self._weak})"
