from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from agents import AbstractAgent

# Ein Fake-Modell, damit der Optimizer und save_checkpoint nicht abstürzen

# TODO: REMOVE THIS DUMMY AGENT AFTER TESTING IS COMPLETE


class DummyModel(nn.Module):
    def __init__(self, state_dim: tuple, action_dim: tuple):
        super().__init__()
        # Wir brauchen mindestens einen Parameter, sonst meckert der Optimizer
        self.dummy_layer = nn.Linear(1, 1)
        self.action_dim = action_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class DummyAgent(AbstractAgent):
    def __init__(self, agent_config: dataclass, opponent_config: dataclass, state_dim: int, action_dim: int, train_env: gym.Env, eval_env: gym.Env) -> None:
        # Wir übergeben die DummyModel-Klasse an die Basis
        super().__init__(
            agent_config=agent_config, opponent_config=opponent_config, model=DummyModel, state_dim=state_dim, action_dim=action_dim, train_env=train_env, eval_env=eval_env
        )
        self.action_dim = action_dim

    def select_action(self, state: np.ndarray) -> np.ndarray:
        """Gibt eine zufällige Aktion zurück."""
        # Hockey Actions sind continuous zwischen -1 und 1
        return np.random.uniform(-1, 1, size=(self.action_dim,)).astype(np.float32)

    def _train(self, batch: np.ndarray) -> dict:
        """Simuliert einen Training-Step (ohne Backprop)."""
        # Wir geben Fake-Metriken zurück, um das W&B Logging zu testen
        return {
            "loss": torch.tensor(np.random.rand()),  # Zufälliger Loss
            "q_mean": 0.5,  # Fake Q-Value
            "grad_norm": 0.0,  # Fake Gradient
        }
