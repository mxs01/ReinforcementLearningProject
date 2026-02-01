"""
@fileoverview: Self-Play Training für graduelles Lernen gegen frühere Versionen des Agenten.

Self-Play Strategie:
1. Opponent Pool: Sammlung früherer Agent-Versionen
2. Sampling: Zufällige Auswahl eines Gegners pro Episode
3. Checkpointing: Periodisches Hinzufügen neuer Versionen zum Pool
4. ELO Rating: Zuverlässiges Scoring des Agenten über den Pool
"""

import logging
import copy
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import numpy as np
import torch

from hockey.hockey_env import gym, HockeyEnv, Mode, HockeyEnv_BasicOpponent
from agents import AbstractAgent, init_agent
from replay_buffer import init_replay_buffer
from replay_buffer.base import AbstractReplayBuffer
from utils.constants import ENABLE_WANDB_LOGGING, ENTITY_NAME, PROJECT_NAME, TRAINING_SEEDS, EVALUATION_SEEDS
from utils.custom_parser import TrainingCLIParser, TrainingConfig
from utils.logger import setup_logger
import wandb

# === ELO Evaluation Konfiguration ===
ELO_EVAL_FREQUENCY = 10000  # Alle N Steps ELO-Evaluation durchführen
ELO_EVAL_EPISODES = 50      # Anzahl Episoden pro ELO-Evaluation


# === ELO Rating Konstanten ===
ELO_INITIAL_RATING = 1500.0  # Standard-Startrating
ELO_K_FACTOR = 32.0          # K-Faktor für Rating-Updates (höher = schnellere Anpassung)
ELO_K_FACTOR_NEW = 64.0      # Höherer K-Faktor für neue Spieler (erste N Spiele)
ELO_NEW_PLAYER_GAMES = 30    # Anzahl Spiele bis normaler K-Faktor gilt


@dataclass
class ELOPlayer:
    """Repräsentiert einen Spieler im ELO-System."""
    rating: float = ELO_INITIAL_RATING
    games_played: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    rating_history: List[float] = field(default_factory=list)
    
    def __post_init__(self):
        self.rating_history.append(self.rating)
    
    @property
    def k_factor(self) -> float:
        """Dynamischer K-Faktor basierend auf Spielerfahrung."""
        if self.games_played < ELO_NEW_PLAYER_GAMES:
            return ELO_K_FACTOR_NEW
        return ELO_K_FACTOR
    
    @property
    def win_rate(self) -> float:
        """Berechnet die Win-Rate des Spielers."""
        if self.games_played == 0:
            return 0.0
        return self.wins / self.games_played
    
    def update_rating(self, new_rating: float) -> None:
        """Aktualisiert das Rating und speichert in History."""
        self.rating = new_rating
        self.rating_history.append(new_rating)


class ELORatingSystem:
    """
    ELO Rating System für Self-Play Training.
    
    Das System berechnet und verwaltet ELO-Ratings für den trainierenden
    Agenten sowie alle Gegner im Opponent Pool.
    """
    
    def __init__(self):
        """Initialisiert das ELO-System."""
        # Rating für den aktuellen (trainierenden) Agenten
        self.current_agent = ELOPlayer()
        
        # Ratings für Gegner im Pool (key = step bei dem der Gegner hinzugefügt wurde)
        self.opponent_ratings: dict[int, ELOPlayer] = {}
        
        # Rating für Built-in Gegner (weak opponent)
        self.builtin_opponent = ELOPlayer(rating=1200.0)  # Schwächer als Startrating
        
        # Match-Historie für Analyse
        self.match_history: List[dict] = []
    
    @staticmethod
    def expected_score(rating_a: float, rating_b: float) -> float:
        """
        Berechnet den erwarteten Score für Spieler A gegen Spieler B.
        
        Args:
            rating_a: ELO-Rating von Spieler A
            rating_b: ELO-Rating von Spieler B
            
        Returns:
            Erwarteter Score (0 bis 1)
        """
        return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))
    
    def update_ratings(
        self,
        agent_score: float,
        opponent_step: Optional[int],
    ) -> Tuple[float, float]:
        """
        Aktualisiert die ELO-Ratings nach einem Match.
        
        Args:
            agent_score: Ergebnis für den Agenten (1.0 = Sieg, 0.5 = Unentschieden, 0.0 = Niederlage)
            opponent_step: Step des Gegners (None = Built-in Gegner)
            
        Returns:
            Tuple von (neues Agent-Rating, Rating-Änderung)
        """
        # Hole Opponent-Rating
        if opponent_step is None:
            opponent = self.builtin_opponent
        else:
            if opponent_step not in self.opponent_ratings:
                # Neuer Gegner, initialisiere mit aktuellem Agent-Rating
                self.opponent_ratings[opponent_step] = ELOPlayer(
                    rating=self.current_agent.rating
                )
            opponent = self.opponent_ratings[opponent_step]
        
        # Berechne erwartete Scores
        expected_agent = self.expected_score(self.current_agent.rating, opponent.rating)
        expected_opponent = 1.0 - expected_agent
        
        # Berechne Rating-Änderungen
        agent_delta = self.current_agent.k_factor * (agent_score - expected_agent)
        opponent_delta = opponent.k_factor * ((1.0 - agent_score) - expected_opponent)
        
        # Alte Ratings für Logging
        old_agent_rating = self.current_agent.rating
        
        # Update Ratings
        self.current_agent.update_rating(self.current_agent.rating + agent_delta)
        opponent.update_rating(opponent.rating + opponent_delta)
        
        # Update Statistiken
        self.current_agent.games_played += 1
        opponent.games_played += 1
        
        if agent_score == 1.0:
            self.current_agent.wins += 1
            opponent.losses += 1
        elif agent_score == 0.0:
            self.current_agent.losses += 1
            opponent.wins += 1
        else:
            self.current_agent.draws += 1
            opponent.draws += 1
        
        # Match-Historie speichern
        self.match_history.append({
            "agent_rating_before": old_agent_rating,
            "agent_rating_after": self.current_agent.rating,
            "opponent_step": opponent_step,
            "opponent_rating": opponent.rating,
            "agent_score": agent_score,
            "rating_delta": agent_delta,
        })
        
        return self.current_agent.rating, agent_delta
    
    def add_opponent(self, step: int) -> None:
        """Registriert einen neuen Gegner mit dem aktuellen Agent-Rating."""
        self.opponent_ratings[step] = ELOPlayer(rating=self.current_agent.rating)
        logging.info(f"ELO: New opponent at step {step} initialized with rating {self.current_agent.rating:.1f}")
    
    def get_opponent_rating(self, step: Optional[int]) -> float:
        """Gibt das Rating eines Gegners zurück."""
        if step is None:
            return self.builtin_opponent.rating
        return self.opponent_ratings.get(step, ELOPlayer()).rating
    
    def get_stats(self) -> dict:
        """Gibt ELO-Statistiken zurück."""
        opponent_ratings = [p.rating for p in self.opponent_ratings.values()]
        
        stats = {
            "agent_elo": self.current_agent.rating,
            "agent_games": self.current_agent.games_played,
            "agent_win_rate": self.current_agent.win_rate,
            "agent_wins": self.current_agent.wins,
            "agent_losses": self.current_agent.losses,
            "agent_draws": self.current_agent.draws,
            "num_rated_opponents": len(self.opponent_ratings),
        }
        
        if opponent_ratings:
            stats.update({
                "opponent_elo_mean": np.mean(opponent_ratings),
                "opponent_elo_std": np.std(opponent_ratings),
                "opponent_elo_min": np.min(opponent_ratings),
                "opponent_elo_max": np.max(opponent_ratings),
            })
        
        # Rating-Entwicklung (letzte N Spiele)
        if len(self.current_agent.rating_history) > 1:
            recent_history = self.current_agent.rating_history[-100:]
            stats["agent_elo_trend"] = recent_history[-1] - recent_history[0]
        
        return stats
    
    def get_rating_based_weights(self, opponent_steps: List[int]) -> np.ndarray:
        """
        Berechnet Sampling-Gewichte basierend auf ELO-Differenz.
        
        Gegner mit ähnlichem Rating werden bevorzugt (optimal für Lernen).
        
        Args:
            opponent_steps: Liste der verfügbaren Gegner-Steps
            
        Returns:
            Normalisierte Gewichte für Sampling
        """
        if not opponent_steps:
            return np.array([])
        
        agent_rating = self.current_agent.rating
        weights = []
        
        for step in opponent_steps:
            opp_rating = self.get_opponent_rating(step)
            # Gaußsche Gewichtung: Höher wenn Rating ähnlich
            rating_diff = abs(agent_rating - opp_rating)
            # Standardabweichung von 200 ELO-Punkten
            weight = np.exp(-(rating_diff ** 2) / (2 * 200 ** 2))
            weights.append(weight)
        
        weights = np.array(weights, dtype=np.float32)
        
        # Normalisieren
        if weights.sum() > 0:
            weights = weights / weights.sum()
        else:
            weights = np.ones_like(weights) / len(weights)
        
        return weights


class OpponentPool:
    """Pool früherer Agent-Versionen für Self-Play Training mit ELO-Rating."""

    def __init__(
        self,
        max_pool_size: int = 20,
        latest_opponent_prob: float = 0.5,
        include_weak_opponent: bool = True,
        use_elo_sampling: bool = True,
    ):
        """
        Args:
            max_pool_size: Maximale Anzahl gespeicherter Gegner
            latest_opponent_prob: Wahrscheinlichkeit, den neuesten Gegner zu wählen
            include_weak_opponent: Ob der schwache Built-in Gegner im Pool sein soll
            use_elo_sampling: Ob ELO-basiertes Sampling verwendet werden soll
        """
        self.max_pool_size = max_pool_size
        self.latest_opponent_prob = latest_opponent_prob
        self.include_weak_opponent = include_weak_opponent
        self.use_elo_sampling = use_elo_sampling

        # Deque für FIFO-Verhalten bei vollem Pool
        self.opponents: deque[dict] = deque(maxlen=max_pool_size)

        # Marker für Built-in Gegner (weak/strong)
        self._use_builtin_opponent = include_weak_opponent
        
        # ELO Rating System
        self.elo_system = ELORatingSystem()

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
        
        # Registriere im ELO-System
        self.elo_system.add_opponent(step)
        
        logging.info(
            f"Added opponent from step {step} to pool. Pool size: {len(self.opponents)}"
        )

    def sample_opponent(self) -> Optional[dict]:
        """
        Wählt einen zufälligen Gegner aus dem Pool.
        
        Verwendet ELO-basiertes Sampling wenn aktiviert, um Gegner mit
        ähnlichem Rating zu bevorzugen.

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

        # Hole alle Opponent-Steps für Sampling
        opponent_steps = [opp["step"] for opp in self.opponents]
        
        if self.use_elo_sampling:
            # ELO-basiertes Sampling: Bevorzuge Gegner mit ähnlichem Rating
            weights = self.elo_system.get_rating_based_weights(opponent_steps)
        else:
            # Fallback: Bias zu neueren Gegnern
            weights = np.arange(1, len(self.opponents) + 1, dtype=np.float32)
            weights = weights / weights.sum()

        idx = np.random.choice(len(self.opponents), p=weights)
        return self.opponents[idx]
    
    def update_elo(self, agent_score: float, opponent_step: Optional[int]) -> Tuple[float, float]:
        """
        Aktualisiert die ELO-Ratings nach einem Match.
        
        Args:
            agent_score: 1.0 für Sieg, 0.5 für Unentschieden, 0.0 für Niederlage
            opponent_step: Step des Gegners (None für Built-in)
            
        Returns:
            Tuple von (neues Agent-Rating, Rating-Änderung)
        """
        return self.elo_system.update_ratings(agent_score, opponent_step)
    
    def get_elo_stats(self) -> dict:
        """Gibt ELO-Statistiken zurück."""
        return self.elo_system.get_stats()

    def get_pool_stats(self) -> dict:
        """Gibt Statistiken über den Opponent Pool und ELO zurück."""
        if len(self.opponents) == 0:
            base_stats = {"pool_size": 0, "oldest_step": None, "newest_step": None}
        else:
            base_stats = {
                "pool_size": len(self.opponents),
                "oldest_step": self.opponents[0]["step"],
                "newest_step": self.opponents[-1]["step"],
            }
        
        # ELO-Statistiken hinzufügen
        elo_stats = self.elo_system.get_stats()
        base_stats.update(elo_stats)
        
        return base_stats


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


def evaluate_elo(
    env: HockeyEnv,
    agent: AbstractAgent,
    opponent_pool: OpponentPool,
    seeds: list[int],
    step: int,
) -> dict:
    """
    Führt eine deterministische ELO-Evaluation mit festen Seeds durch.
    
    Diese Funktion evaluiert den Agenten gegen Gegner aus dem Pool
    mit festen Seeds für reproduzierbare Ergebnisse. ELO wird NUR hier
    aktualisiert, nicht während des Trainings.
    
    Args:
        env: Hockey Environment
        agent: Der zu evaluierende Agent
        opponent_pool: Pool mit Gegner-Versionen
        seeds: Liste von Seeds für reproduzierbare Evaluation
        step: Aktueller Training-Step (für Logging)
        
    Returns:
        dict mit ELO-Statistiken und Evaluations-Ergebnissen
    """
    agent._set_model_to_eval()
    
    results = {
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "total_reward": 0.0,
        "episodes": 0,
    }
    
    with torch.no_grad():
        for episode_idx, seed in enumerate(seeds):
            # Gegner für diese Episode auswählen
            current_opponent = None
            opponent_step = None
            
            if len(opponent_pool.opponents) > 0:
                sampled = opponent_pool.sample_opponent()
                if sampled is not None:
                    opponent_step = sampled["step"]
                    current_opponent = create_opponent_agent(
                        agent_config=sampled["agent_config"],
                        state_dim=agent.state_dim,
                        action_dim=agent.action_dim,
                        opponent_state_dict=sampled["state_dict"],
                    )
            
            # Episode mit festem Seed spielen
            state, _ = env.reset(seed=int(seed))
            episode_reward = 0.0
            
            while True:
                # Agent Action (ohne Exploration - eval mode)
                action = agent.select_action(state)
                if isinstance(action, tuple):
                    action = action[0]
                
                # Gegner Action
                if current_opponent is not None:
                    obs_opponent = env.obs_agent_two()
                    opponent_action = current_opponent.select_action(obs_opponent)
                    if isinstance(opponent_action, tuple):
                        opponent_action = opponent_action[0]
                    next_state, reward, terminated, truncated, info = env.step(
                        np.hstack([action, opponent_action])
                    )
                else:
                    # Built-in opponent
                    next_state, reward, terminated, truncated, info = env.step(action)
                
                episode_reward += reward
                done = terminated or truncated
                
                if done:
                    winner = info.get("winner", 0)
                    
                    # ELO-Score bestimmen
                    if winner == 1:
                        agent_score = 1.0
                        results["wins"] += 1
                    elif winner == -1:
                        agent_score = 0.0
                        results["losses"] += 1
                    else:
                        agent_score = 0.5
                        results["draws"] += 1
                    
                    results["total_reward"] += episode_reward
                    results["episodes"] += 1
                    
                    # ELO-Rating aktualisieren (basierend auf Evaluation!)
                    new_elo, elo_delta = opponent_pool.update_elo(
                        agent_score=agent_score,
                        opponent_step=opponent_step,
                    )
                    break
                
                state = next_state
    
    # Statistiken berechnen
    total_games = results["episodes"]
    results["win_rate"] = results["wins"] / total_games if total_games > 0 else 0.0
    results["avg_reward"] = results["total_reward"] / total_games if total_games > 0 else 0.0
    
    # ELO-Stats hinzufügen
    elo_stats = opponent_pool.get_elo_stats()
    results.update(elo_stats)
    
    # Logging
    logging.info("=" * 60)
    logging.info(f"ELO Evaluation at Step {step}")
    logging.info(f"  Episodes: {total_games} | Win Rate: {results['win_rate']:.2%}")
    logging.info(f"  Avg Reward: {results['avg_reward']:.2f}")
    logging.info(f"  Agent ELO: {elo_stats['agent_elo']:.1f} (Games: {elo_stats['agent_games']})")
    logging.info("=" * 60)
    
    # Wandb Logging
    wandb.log({
        "elo_eval/win_rate": results["win_rate"],
        "elo_eval/avg_reward": results["avg_reward"],
        "elo_eval/agent_elo": elo_stats["agent_elo"],
        "elo_eval/agent_games": elo_stats["agent_games"],
        "elo_eval/agent_wins": elo_stats["agent_wins"],
        "elo_eval/agent_losses": elo_stats["agent_losses"],
        "elo_eval/agent_draws": elo_stats["agent_draws"],
        "step": step,
    })
    
    if "opponent_elo_mean" in elo_stats:
        wandb.log({
            "elo_eval/opponent_elo_mean": elo_stats["opponent_elo_mean"],
            "step": step,
        })
    
    agent._set_model_to_train()
    
    return results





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
    Self-Play Training Loop mit ELO-Rating-System.

    Args:
        env: Hockey Environment
        replay_buffer: Experience Replay Buffer
        agent: Der zu trainierende Agent
        config: Training Konfiguration
        opponent_pool: Pool für Gegner-Versionen (mit ELO-System)
        opponent_update_freq: Frequenz zum Hinzufügen neuer Gegner
        self_play_start_step: Ab welchem Step Self-Play beginnt
    """
    logging.info("Starting Self-Play training loop with ELO rating system...")

    state, _ = env.reset()

    rewards = []
    episode_reward = 0.0
    episode_wins = 0
    episode_count = 0
    
    # ELO-Tracking für aktuelle Episode
    current_opponent_step: Optional[int] = None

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

            # Win tracking (ohne ELO-Update - das passiert in evaluate_elo)
            winner = info.get("winner", 0)
            if winner == 1:
                episode_wins += 1

            episode_count += 1

            # Logging
            if episode_count % 100 == 0:
                avg_reward = np.mean(rewards[-100:])
                win_rate = episode_wins / 100
                pool_stats = opponent_pool.get_pool_stats()

                logging.info(
                    f"Step {step} | Episodes: {episode_count} | "
                    f"Avg Reward: {avg_reward:.2f} | Win Rate (Training): {win_rate:.2%} | "
                    f"Pool Size: {pool_stats['pool_size']}"
                )

                # Wandb Logging (Training-Metriken, ohne ELO - ELO wird bei Evaluation geloggt)
                wandb.log({
                    "train/episode_reward": avg_reward,
                    "train/win_rate": win_rate,
                    "train/pool_size": pool_stats["pool_size"],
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
                    current_opponent_step = sampled["step"]
                    current_opponent = create_opponent_agent(
                        agent_config=sampled["agent_config"],
                        state_dim=agent.state_dim,
                        action_dim=agent.action_dim,
                        opponent_state_dict=sampled["state_dict"],
                    )
                else:
                    current_opponent = None
                    current_opponent_step = None
            else:
                current_opponent_step = None
        else:
            state = next_state

        # === Training Step ===
        if step > config.warmup_steps and step % config.train_frequency == 0:
            if config.replay_buffer.buffer_name == "PRIORITIZED":
                batch, idxs, weights = replay_buffer.sample_batch(batch_size=config.batch_size)
                # train the policy network
                loss, td_errors = agent.training_step(batch=batch, step=step, weights=weights)
                # update priorities
                replay_buffer.update_priorities(idxs=idxs, td_errors=td_errors)
            else:  # assuming STANDARD replay buffer as default
                batch = replay_buffer.sample_batch(batch_size=config.batch_size)
                # train the policy network
                loss, _ = agent.training_step(batch=batch, step=step)

            # === ELO Evaluation (mit festen Seeds) ===
            if step % config.agent.eval_frequency == 0 and step > 0:
                evaluate_elo(
                    env=env,
                    agent=agent,
                    opponent_pool=opponent_pool,
                    seeds=TRAINING_SEEDS,
                    step=step,
                )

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

    # Opponent Pool erstellen (mit ELO-System)
    opponent_pool = OpponentPool(
        max_pool_size=OPPONENT_POOL_SIZE,
        latest_opponent_prob=LATEST_OPPONENT_PROB,
        use_elo_sampling=True,  # ELO-basiertes Gegner-Sampling aktiviert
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
