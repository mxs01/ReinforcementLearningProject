from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Sequence, TypedDict

import pytest
import wandb

from configs import LeagueTrainingConfig
from configs.agents import AgentConfig
from configs.replay_buffer import ReplayBufferConfig
from league.matchmaking import ClassicMatchmaker, EloScorer, PayOffMatrix
from league.opponent_pool import OpponentPool
from league.orchestrator import Orchestrator
from train_league import train_league


@dataclass
class DummyTransition:
    state: int
    action: int
    reward: float
    next_state: int
    done: bool


class DummyBatch(TypedDict):
    buffer_id: str
    batch_size: int


class EpisodeResult(TypedDict):
    winner: int | None
    score_main: float
    score_opponent: float
    steps: int
    transitions: list[DummyTransition]
    snapshot_taken: bool
    main_id: int
    opponent_id: int


class DummyAgent:
    def __init__(self, name: str) -> None:
        self.name = name
        self.trained_batches: list[str] = []

    def training_step(self, batch: DummyBatch, step: int, weights: Sequence[float] | None = None, log_prefix: str = "train") -> tuple[float, None]:
        self.trained_batches.append(batch["buffer_id"])
        return 1.0, None


class DummyReplayBuffer:
    def __init__(self, buffer_id: str) -> None:
        self.buffer_id = buffer_id
        self.added_states: list[int] = []

    def add_experience(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        self.added_states.append(state)

    def sample_batch(self, batch_size: int) -> DummyBatch:
        return {"buffer_id": self.buffer_id, "batch_size": batch_size}

    def update_priorities(self, idxs: Sequence[int], td_errors: Sequence[float]) -> None:
        return None


@dataclass
class DummyRole:
    agent_id: int
    role: SimpleNamespace
    win_rate: float = 0.0


class DummyWorker:
    def __init__(self, agent_id: int, role_name: str, steps: int = 1) -> None:
        self._role = DummyRole(
            agent_id=agent_id, role=SimpleNamespace(name=role_name))
        self._steps = steps

    def get_role(self) -> DummyRole:
        return self._role

    def run_episode(self, agent_id: int) -> EpisodeResult:
        transition = DummyTransition(
            state=agent_id,
            action=0,
            reward=1.0,
            next_state=agent_id + 1,
            done=True,
        )
        return {
            "winner": None,
            "score_main": 1.0,
            "score_opponent": 0.0,
            "steps": self._steps,
            "transitions": [transition],
            "snapshot_taken": False,
            "main_id": agent_id,
            "opponent_id": 999,
        }

    def check_exploiter_reset(self) -> bool:
        return False

    def reset_exploiter_stats(self) -> None:
        return None


def _make_config(timesteps: int) -> LeagueTrainingConfig:
    return LeagueTrainingConfig(
        agent=AgentConfig(agent_mode="SAC", agent_filename="agent"),
        replay_buffer=ReplayBufferConfig(
            buffer_name="STANDARD", buffer_size=32),
        batch_size=1,
        optimize=False,
        n_trials=1,
        warmup_steps=0,
        timesteps=timesteps,
        train_frequency=1,
        update_frequency=1,
        checkpoint_frequency=1000,
        action_repeats=1,
        agent_filename="agent",
        no_display=True,
        log_level="INFO",
        file_logging=False,
        opponent_model_dir="",
        opponent_model_filename="",
        apply_custom_opponent=False,
        opponent_pool_size=3,
        initial_elo=1000.0,
        k_factor=32.0,
        pfsp_epsilon=0.1,
        main_agent_snapshot_frequency=1000,
        main_agent_id=1,
        main_exploiter_reset_win_rate_threshold=0.5,
        main_exploiter_min_games_before_reset=1,
        league_exploiter_snapshot_win_rate_threshold=0.5,
        league_exploiter_min_games_before_snapshot=1,
        eval_episodes=1,
        eval_frequency=1000,
        enable_main_exploiter=True,
        enable_league_exploiter=False,
        disable_snapshots=True,
        utd_ratio=1,
    )


def test_train_league_integration_uses_role_specific_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wandb, "log", lambda *args, **kwargs: None)

    config = _make_config(timesteps=2)

    opponent_pool = OpponentPool(max_pool_size=5)
    payoff_matrix = PayOffMatrix(opponent_pool_size=5)
    elo_scorer = EloScorer(initial_elo=1000.0, k_factor=32.0)
    matchmaker = ClassicMatchmaker(
        main_agent_id=config.main_agent_id,
        payoff_matrix=payoff_matrix,
        scorer=elo_scorer,
        epsilon_pfsp=config.pfsp_epsilon,
    )
    orchestrator = Orchestrator(
        opponent_pool=opponent_pool, matchmaker=matchmaker)

    main_agent = DummyAgent("main")
    exploiter_agent = DummyAgent("exploiter")

    main_id, _ = opponent_pool.add_agent(main_agent)
    exploiter_id, _ = opponent_pool.add_agent(exploiter_agent)

    main_worker = DummyWorker(
        agent_id=main_id, role_name="main_agent", steps=1)
    exploiter_worker = DummyWorker(
        agent_id=exploiter_id, role_name="main_exploiter", steps=1)

    buffers = {
        main_id: DummyReplayBuffer("main_buffer"),
        exploiter_id: DummyReplayBuffer("exploiter_buffer"),
    }

    train_league(
        orchestrator=orchestrator,
        main_worker=main_worker,
        exploiter_workers=[exploiter_worker],
        main_agent_id=main_id,
        main_exploiter_id=exploiter_id,
        league_exploiter_id=None,
        config=config,
        replay_buffers=buffers,
        evaluator=None,
    )

    assert buffers[main_id].added_states == [main_id]
    assert buffers[exploiter_id].added_states == [exploiter_id]
    assert main_agent.trained_batches == ["main_buffer"]
    assert exploiter_agent.trained_batches == ["exploiter_buffer"]
