# utils/pink_noise.py
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class PinkNoiseConfig:
    action_dim: int
    beta: float = 1.0          # 1.0 ~ pink; we keep it for completeness
    scale: float = 0.05        # overall std multiplier
    n_stages: int = 6          # number of low-pass stages (more = redder/smoother)
    min_alpha: float = 0.02    # smallest smoothing factor (slowest stage)
    max_alpha: float = 0.5     # largest smoothing factor (fastest stage)
    seed: int | None = None
    reset_on_done: bool = True


class PinkNoiseProcess:
    """
    Practical pink-ish noise generator for continuous control.

    Produces temporally correlated noise by mixing several low-pass filtered
    white noise processes with different time constants.

    - sample() -> (action_dim,) float32
    - reset() resets internal state (call at episode boundaries)
    """

    def __init__(self, cfg: PinkNoiseConfig):
        assert cfg.action_dim > 0
        assert cfg.n_stages >= 1
        assert 0.0 < cfg.min_alpha <= cfg.max_alpha <= 1.0
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        # Geometric spacing of smoothing factors -> mixture of time-scales
        if cfg.n_stages == 1:
            self.alphas = np.array([cfg.max_alpha], dtype=np.float32)
        else:
            self.alphas = np.geomspace(cfg.min_alpha, cfg.max_alpha, cfg.n_stages).astype(np.float32)

        # state per stage and action dim
        self._state = np.zeros((cfg.n_stages, cfg.action_dim), dtype=np.float32)

    def reset(self) -> None:
        self._state[...] = 0.0

    def sample(self) -> np.ndarray:
        """
        Return temporally correlated noise ~ approx 1/f.
        Output is scaled by cfg.scale.
        """
        # white noise per stage & dim
        w = self.rng.standard_normal(self._state.shape).astype(np.float32)

        # low-pass filter update for each stage
        # state_i <- (1-alpha_i)*state_i + alpha_i*w_i
        # broadcast alphas over action_dim
        a = self.alphas[:, None]
        self._state = (1.0 - a) * self._state + a * w

        # mix stages (equal weights). This yields pink-ish spectrum.
        x = self._state.mean(axis=0)

        # Normalize roughly to unit std across dims (helps scale be interpretable)
        # Avoid division by zero; with mean of multiple stages std won't be 0.
        std = float(np.std(x) + 1e-8)
        x = x / std

        return (self.cfg.scale * x).astype(np.float32)