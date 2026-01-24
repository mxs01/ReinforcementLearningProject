"""
@fileoverview: Self-Play Training für graduelles Lernen gegen frühere Versionen des Agenten.

Self-Play Strategie:
1. Opponent Pool: Sammlung früherer Agent-Versionen
2. Sampling: Zufällige Auswahl eines Gegners pro Episode
3. Checkpointing: Periodisches Hinzufügen neuer Versionen zum Pool
"""

import logging
import copy
import random
from collections import deque
from typing import Optional
import numpy as np
import torch

from hockey.hockey_env import gym, HockeyEnv, Mode, HockeyEnv_BasicOpponent
from agents import AbstractAgent, init_agent
from replay_buffer import init_replay_buffer
from replay_buffer.base import AbstractReplayBuffer
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, PROJECT_NAME, TRAINING_SEEDS
from utils.custom_parser import TrainingCLIParser, TrainingConfig
from utils.logger import setup_logger
import wandb


class OpponentPool:
    """Pool früherer Agent-Versionen für Self-Play Training."""

    def __init__(
        self,
        max_pool_size: int = 20,
        latest_opponent_prob: float = 0.5,
        include_weak_opponent: bool = True,
    ):
        """
        Args:
            max_pool_size: Maximale Anzahl gespeicherter Gegner
            latest_opponent_prob: Wahrscheinlichkeit, den neuesten Gegner zu wählen
            include_weak_opponent: Ob der schwache Built-in Gegner im Pool sein soll
        """
        self.max_pool_size = max_pool_size
        self.latest_opponent_prob = latest_opponent_prob
        self.include_weak_opponent = include_weak_opponent

        # Deque für FIFO-Verhalten bei vollem Pool
        self.opponents: deque[dict] = deque(maxlen=max_pool_size)

        # Marker für Built-in Gegner (weak/strong)
        self._use_builtin_opponent = include_weak_opponent

    def add_opponent(self, agent: AbstractAgent, step: int) -> None:
        """Fügt eine Kopie des aktuellen Agenten zum Pool hinzu."""
        # Speichere State-Dict als Deep Copy
        state_dict = {
            name: network.state_dict()
            for name, network in agent.networks.items()
        }

        opponent_entry = {
            "state_dict": copy.deepcopy(state_dict),
            "step": step,
            "agent_config": agent.agent_config,
        }

        self.opponents.append(opponent_entry)
        logging.info(
            f"Added opponent from step {step} to pool. Pool size: {len(self.opponents)}")

    def sample_opponent(self) -> Optional[dict]:
        """
        Wählt einen zufälligen Gegner aus dem Pool.

        Returns:
            None wenn Built-in Gegner verwendet werden soll,
            sonst dict mit State-Dict des gewählten Gegners
        """
        # Falls Pool leer, immer Built-in verwenden
        if len(self.opponents) == 0:
            return None

        # Mit gewisser Wahrscheinlichkeit den neuesten Gegner wählen
        if random.random() < self.latest_opponent_prob:
            return self.opponents[-1]

        # Ansonsten zufällig aus Pool wählen (mit Bias zu neueren Gegnern)
        weights = np.arange(1, len(self.opponents) + 1, dtype=np.float32)
        weights = weights / weights.sum()

        idx = np.random.choice(len(self.opponents), p=weights)
        return self.opponents[idx]

    def get_pool_stats(self) -> dict:
        """Gibt Statistiken über den Opponent Pool zurück."""
        if len(self.opponents) == 0:
            return {"pool_size": 0, "oldest_step": None, "newest_step": None}

        return {
            "pool_size": len(self.opponents),
            "oldest_step": self.opponents[0]["step"],
            "newest_step": self.opponents[-1]["step"],
        }


def create_opponent_agent(
    agent_config,
    state_dim: tuple,
    action_dim: tuple,
    opponent_state_dict: dict,
) -> AbstractAgent:
    """Erstellt einen Gegner-Agenten aus einem gespeicherten State-Dict."""
    opponent = init_agent(
        agent_config=agent_config,
        state_dim=state_dim,
        action_dim=action_dim,
        train_env=None,
        eval_env=None,
    )

    # Lade gespeicherte Weights
    for name, state_dict in opponent_state_dict.items():
        if name in opponent.networks:
            opponent.networks[name].load_state_dict(state_dict)

    opponent._set_model_to_eval()
    return opponent


def train_self_play(
    env: HockeyEnv,
    replay_buffer: AbstractReplayBuffer,
    agent: AbstractAgent,
    config: TrainingConfig,
    opponent_pool: OpponentPool,
    opponent_update_freq: int = 50000,  # Alle N Steps neuen Gegner hinzufügen
    self_play_start_step: int = 100000,  # Ab wann Self-Play starten
) -> None:
    """
    Self-Play Training Loop.

    Args:
        env: Hockey Environment
        replay_buffer: Experience Replay Buffer
        agent: Der zu trainierende Agent
        config: Training Konfiguration
        opponent_pool: Pool für Gegner-Versionen
        opponent_update_freq: Frequenz zum Hinzufügen neuer Gegner
        self_play_start_step: Ab welchem Step Self-Play beginnt
    """
    logging.info("Starting Self-Play training loop...")

    state, _ = env.reset()

    rewards = []
    episode_reward = 0.0
    episode_wins = 0
    episode_count = 0

    # Aktiver Gegner (None = Built-in weak opponent)
    current_opponent: Optional[AbstractAgent] = None

    for step in range(config.timesteps):
        # === Gegner-Management ===
        # Neuen Gegner zum Pool hinzufügen
        if step > 0 and step % opponent_update_freq == 0:
            opponent_pool.add_opponent(agent, step)

        # Ab self_play_start_step auf Self-Play umschalten
        use_self_play = step >= self_play_start_step and len(
            opponent_pool.opponents) > 0

        # === Action Selection ===
        # Agent Action
        action, _ = agent.select_action(state=state)

        # Opponent Action (wenn Self-Play aktiv)
        if use_self_play and current_opponent is not None:
            # Beobachtung aus Sicht des Gegners
            obs_opponent = env.obs_agent_two()
            with torch.no_grad():
                # Opponent ist im eval mode, gibt nur action zurück
                opponent_action = current_opponent.select_action(
                    state=obs_opponent)
        else:
            opponent_action = None  # Built-in opponent

        # === Environment Step ===
        total_reward = 0.0
        for _ in range(config.action_repeats):
            if opponent_action is not None:
                # Self-Play: Beide Aktionen übergeben
                next_state, reward, terminated, truncated, info = env.step(
                    np.hstack([action, opponent_action])
                )
            else:
                # Built-in Opponent
                next_state, reward, terminated, truncated, info = env.step(
                    action)

            total_reward += reward
            done = terminated or truncated
            if done:
                break

        # === Experience speichern ===
        replay_buffer.add_experience(
            state=state,
            action=action,
            reward=total_reward,
            next_state=next_state,
            done=done,
        )

        episode_reward += total_reward

        if done:
            rewards.append(episode_reward)

            # Win tracking
            if info.get("winner", 0) == 1:
                episode_wins += 1

            episode_count += 1

            # Logging
            if episode_count % 100 == 0:
                avg_reward = np.mean(rewards[-100:])
                win_rate = episode_wins / 100
                pool_stats = opponent_pool.get_pool_stats()

                logging.info(
                    f"Step {step} | Episodes: {episode_count} | "
                    f"Avg Reward: {avg_reward:.2f} | Win Rate: {win_rate:.2%} | "
                    f"Pool Size: {pool_stats['pool_size']}"
                )

                wandb.log({
                    "episode_reward": avg_reward,
                    "win_rate": win_rate,
                    "pool_size": pool_stats["pool_size"],
                    "step": step,
                })

                episode_wins = 0

            # Reset für nächste Episode
            state, _ = env.reset()
            episode_reward = 0.0

            # Neuen Gegner für nächste Episode wählen
            if use_self_play:
                sampled = opponent_pool.sample_opponent()
                if sampled is not None:
                    current_opponent = create_opponent_agent(
                        agent_config=sampled["agent_config"],
                        state_dim=agent.state_dim,
                        action_dim=agent.action_dim,
                        opponent_state_dict=sampled["state_dict"],
                    )
                else:
                    current_opponent = None
        else:
            state = next_state

        # === Training Step ===
        if step > config.warmup_steps and step % config.train_frequency == 0:
            batch = replay_buffer.sample_batch(batch_size=config.batch_size)
            loss = agent.training_step(batch=batch, step=step)

        # === Checkpointing ===
        if step % config.checkpoint_frequency == 0 and step > 0:
            agent.save_checkpoint(
                artifact_name=f"{config.agent.agent_mode}_selfplay",
                step=step,
                seeds=TRAINING_SEEDS,
            )


def main() -> None:
    """Entry point für Self-Play Training"""
    config = TrainingCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)
    wandb.config.update(vars(config))

    # === Self-Play Konfiguration ===
    OPPONENT_POOL_SIZE = 20        # Max. Anzahl gespeicherter Gegner
    LATEST_OPPONENT_PROB = 0.5     # Wahrsch. den neuesten Gegner zu wählen
    OPPONENT_UPDATE_FREQ = 50000   # Alle N Steps neuen Gegner hinzufügen
    SELF_PLAY_START = 100000     # Ab wann Self-Play beginnt

    for key, value in vars(config).items():
        logging.info(f"{key:<15}: {value!s:>10}")

    # Hockey Environment direkt instanziieren (ohne Gymnasium-Wrapper)
    # Nutze weak BasicOpponent am Anfang
    env = HockeyEnv_BasicOpponent(mode=Mode.NORMAL, weak_opponent=True)

    state_shape = env.observation_space.shape

    if isinstance(env.action_space, gym.spaces.Box):
        action_dim = env.action_space.shape[0]
    else:
        action_dim = env.action_space.n

    logging.info(f"State: {state_shape} | Actions: {action_dim}")

    # Separate eval environment für Checkpoints
    eval_env = HockeyEnv_BasicOpponent(mode=Mode.NORMAL, weak_opponent=True)

    # Agent initialisieren
    agent = init_agent(
        agent_config=config.agent,
        train_env=env,
        eval_env=eval_env,
        state_dim=state_shape,
        action_dim=(action_dim,),
    )

    # Replay Buffer initialisieren
    replay_buffer = init_replay_buffer(config.replay_buffer)

    # Opponent Pool erstellen
    opponent_pool = OpponentPool(
        max_pool_size=OPPONENT_POOL_SIZE,
        latest_opponent_prob=LATEST_OPPONENT_PROB,
    )

    # Self-Play Training starten
    train_self_play(
        env=env,
        replay_buffer=replay_buffer,
        agent=agent,
        config=config,
        opponent_pool=opponent_pool,
        opponent_update_freq=OPPONENT_UPDATE_FREQ,
        self_play_start_step=SELF_PLAY_START,
    )


if __name__ == "__main__":
    with wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, mode=ENABLE_WANDB_LOGGING):
        main()
