"""
@author: Dominique Mayer
@fileoverview: Exploration noise processes for PPO.

This module provides simple noise processes that can be used during rollout collection.
The processes are intentionally lightweight and stateful to allow temporally correlated
exploration (e.g., OU or pink-ish noise).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class NoiseType(str, Enum):
    """Supported exploration noise types."""

    NONE = "none"
    WHITE = "white"
    PINK = "pink"
    OU = "ou"


@dataclass(frozen=True, slots=True)
class NoiseConfig:
    """Configuration for exploration noise processes.

    Args:
        action_dim: action dimension (number of noise channels)
        noise_type: which noise process to use
        scale: overall noise magnitude (0 disables noise)
        seed: RNG seed for reproducibility
        reset_on_done: if True, reset stateful noise on episode boundaries

        beta: pink exponent (roughly 1.0 for 1/f-like spectrum)
        theta: OU mean-reversion strength
        sigma: OU diffusion scale
    """

    action_dim: int
    noise_type: NoiseType = NoiseType.NONE
    scale: float = 0.0
    seed: Optional[int] = None
    reset_on_done: bool = True

    # Pink
    beta: float = 1.0

    # OU
    theta: float = 0.15
    sigma: float = 0.2


class BaseNoiseProcess:
    """Minimal interface for exploration noise processes."""

    def sample(self) -> np.ndarray:
        """Return a single noise vector with shape (action_dim,)."""
        raise NotImplementedError

    def reset(self) -> None:
        """Reset internal state."""
        return


class WhiteNoiseProcess(BaseNoiseProcess):
    """i.i.d. Gaussian exploration noise."""

    def __init__(self, config: NoiseConfig) -> None:
        self._cfg = config
        self._rng = np.random.default_rng(config.seed)

    def sample(self) -> np.ndarray:
        cfg = self._cfg
        if cfg.scale <= 0.0:
            return np.zeros((cfg.action_dim,), dtype=np.float32)

        x = self._rng.normal(0.0, cfg.scale, size=(cfg.action_dim,))
        return x.astype(np.float32)


class PinkNoiseProcess(BaseNoiseProcess):
    """Approximate pink (1/f^beta) exploration noise via a sum of AR(1) components.

    Implementation note:
    We use multiple OU/AR(1)-like components with log-spaced time constants. The weighted
    sum yields a temporally correlated signal with increased low-frequency power.
    """

    def __init__(
        self,
        config: NoiseConfig,
        n_components: int = 8,
        tau_min: float = 1.0,
        tau_max: float = 256.0,
        eps: float = 1e-8,
    ) -> None:
        self._cfg = config
        self._rng = np.random.default_rng(config.seed)

        # basic configuration
        self._dim = int(config.action_dim)
        self._scale = float(config.scale)
        self._beta = float(config.beta)

        # filter bank setup
        self._n = int(n_components)
        self._eps = float(eps)

        taus = np.geomspace(float(tau_min), float(tau_max), num=self._n).astype(np.float32)
        a = np.exp(-1.0 / taus).astype(np.float32)
        b = np.sqrt(np.maximum(1.0 - a * a, 0.0)).astype(np.float32)

        # heuristic weighting to emphasize low frequencies (larger taus)
        w = (taus ** (self._beta / 2.0)).astype(np.float32)
        w = w / (np.linalg.norm(w) + self._eps)

        self._a = a  # shape [n]
        self._b = b  # shape [n]
        self._w = w  # shape [n]

        # state shape [n, dim]
        self._state = np.zeros((self._n, self._dim), dtype=np.float32)

    def reset(self) -> None:
        self._state.fill(0.0)

    def sample(self) -> np.ndarray:
        if self._scale <= 0.0:
            return np.zeros((self._dim,), dtype=np.float32)

        eps = self._rng.normal(0.0, 1.0, size=(self._n, self._dim)).astype(np.float32)
        self._state = (self._a[:, None] * self._state) + (self._b[:, None] * eps)

        out = (self._w[:, None] * self._state).sum(axis=0)
        return (self._scale * out).astype(np.float32)


class OUNoiseProcess(BaseNoiseProcess):
    """Ornstein-Uhlenbeck exploration noise (temporally correlated)."""

    def __init__(self, config: NoiseConfig) -> None:
        self._cfg = config
        self._rng = np.random.default_rng(config.seed)

        self._dim = int(config.action_dim)
        self._scale = float(config.scale)
        self._theta = float(config.theta)
        self._sigma = float(config.sigma)

        self._state = np.zeros((self._dim,), dtype=np.float32)

    def reset(self) -> None:
        self._state.fill(0.0)

    def sample(self) -> np.ndarray:
        if self._scale <= 0.0:
            return np.zeros((self._dim,), dtype=np.float32)

        dx = (self._theta * (-self._state)) + (self._sigma * self._rng.normal(0.0, 1.0, self._dim))
        self._state = self._state + dx.astype(np.float32)

        return (self._scale * self._state).astype(np.float32)


class PPOExplorationNoise:
    """Thin wrapper to unify different noise processes behind one API."""

    def __init__(self, config: NoiseConfig) -> None:
        self._cfg = config
        self._proc: Optional[BaseNoiseProcess]

        if config.noise_type == NoiseType.NONE:
            self._proc = None
        elif config.noise_type == NoiseType.WHITE:
            self._proc = WhiteNoiseProcess(config)
        elif config.noise_type == NoiseType.PINK:
            self._proc = PinkNoiseProcess(config)
        elif config.noise_type == NoiseType.OU:
            self._proc = OUNoiseProcess(config)
        else:
            raise ValueError(f"Unknown noise type: {config.noise_type}")

    def sample(self) -> np.ndarray:
        """Sample one noise vector."""
        if self._proc is None:
            return np.zeros((self._cfg.action_dim,), dtype=np.float32)
        return self._proc.sample()

    def reset(self) -> None:
        """Reset internal noise state (only if enabled)."""
        if self._proc is not None and self._cfg.reset_on_done:
            self._proc.reset()
