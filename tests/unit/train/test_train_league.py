"""Tests for the train_league training loop function.

Covers: episode collection, training dispatch (standard & prioritized buffers),
wandb logging, exploiter reset flow, evaluation/checkpointing, ELO logging,
and edge cases like missing replay buffers and warmup gating.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Sequence, TypedDict

import pytest
import wandb

from configs import LeagueTrainingConfig
from configs.agents import AgentConfig
from configs.replay_buffer import ReplayBufferConfig
from train_league import train_league

from src.agents import AbstractAgent


# ---------------------------------------------------------------------------
# Dummy helpers (reusable across tests)
# ---------------------------------------------------------------------------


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
        self._reward_normalizer = object()  # placeholder

    def training_step(self, batch: DummyBatch, step: int, weights: Sequence[float] | None = None) -> tuple[float, list[float] | None]:
        self.trained_batches.append(batch["buffer_id"])
        return 1.0, [0.1] if weights is not None else None

    def copy_weights_from(self, other: "DummyAgent") -> None:
        self.name = f"copy_of_{other.name}"

    def save_checkpoint_without_eval(self, **kwargs: object) -> None:
        pass

    def get_entropy_diagnostics(self) -> dict:
        return {"alpha": 0.2}


class DummyReplayBuffer:
    def __init__(self, buffer_id: str) -> None:
        self.buffer_id = buffer_id
        self.added_states: list[int] = []
        self.cleared: bool = False
        self.updated_priorities: list[tuple] = []

    def add_experience(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        self.added_states.append(state)

    def sample_batch(self, batch_size: int) -> DummyBatch:
        return {"buffer_id": self.buffer_id, "batch_size": batch_size}

    def update_priorities(self, idxs: Sequence[int], td_errors: Sequence[float]) -> None:
        self.updated_priorities.append((idxs, td_errors))

    def clear(self) -> None:
        self.cleared = True
        self.added_states.clear()


class PrioritizedDummyReplayBuffer(DummyReplayBuffer):
    """Mimics the prioritized buffer sample interface (returns batch, idxs, weights)."""

    def sample_batch(self, batch_size: int) -> tuple[dict[str, Any], list[int], list[float]]:  # type: ignore[override]
        batch = {"buffer_id": self.buffer_id, "batch_size": batch_size}
        idxs = list(range(batch_size))
        weights = [1.0] * batch_size
        return batch, idxs, weights


@dataclass
class DummyRole:
    agent_id: int
    role: SimpleNamespace
    win_rate: float = 0.0


class DummyWorker:
    def __init__(
        self,
        agent_id: int,
        role_name: str,
        steps: int = 1,
        snapshot_taken: bool = False,
        should_reset: bool = False,
    ) -> None:
        self._role = DummyRole(agent_id=agent_id, role=SimpleNamespace(name=role_name))
        self._steps = steps
        self._snapshot_taken = snapshot_taken
        self._should_reset = should_reset
        self._reset_called = False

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
            "snapshot_taken": self._snapshot_taken,
            "main_id": agent_id,
            "opponent_id": 999,
        }

    def check_exploiter_reset(self) -> bool:
        return self._should_reset

    def reset_exploiter_stats(self) -> None:
        self._reset_called = True


class DummyEloScorer:
    def __init__(self) -> None:
        self._elos: dict[int, float] = {}

    def get_elo_score(self, agent_id: int) -> float:
        return self._elos.get(agent_id, 1000.0)

    def add_agent(self, agent_id: int, current_elo: float = 1000.0) -> None:
        self._elos[agent_id] = current_elo


class DummyMatchmaker:
    def __init__(self) -> None:
        self._elo_scorer = DummyEloScorer()

    def get_elo_scorer(self) -> DummyEloScorer:
        return self._elo_scorer


class DummyOpponentPool:
    def __init__(self, agents: dict[int, DummyAgent]) -> None:
        self._agents = agents

    def get_opponent(self, agent_id: int) -> DummyAgent:
        return self._agents[agent_id]

    def get_agent_ids(self) -> list[int]:
        return list(self._agents.keys())


class DummyOrchestrator:
    def __init__(self, pool: DummyOpponentPool, matchmaker: DummyMatchmaker | None = None) -> None:
        self._pool = pool
        self._matchmaker = matchmaker or DummyMatchmaker()

    def get_opponent_pool(self) -> DummyOpponentPool:
        return self._pool

    def get_matchmaker(self) -> DummyMatchmaker:
        return self._matchmaker


class DummyLeagueEvaluator:
    def __init__(self) -> None:
        self.evaluate_all_calls: list[tuple] = []
        self.update_exploiter_calls: list = []

    def evaluate_all(self, agent: AbstractAgent, step: int = 0) -> dict:
        self.evaluate_all_calls.append((agent, step))
        return {
            "eval/step": step,
            "eval/weak/win_rate": 0.5,
            "eval/strong/win_rate": 0.3,
        }

    def update_exploiter(self, agent: AbstractAgent) -> None:
        self.update_exploiter_calls.append(agent)


# ---------------------------------------------------------------------------
# Config helper
# ---------------------------------------------------------------------------


def _make_config(
    timesteps: int = 2,
    warmup_steps: int = 0,
    train_frequency: int = 1,
    buffer_name: str = "STANDARD",
    eval_frequency: int = 10_000,
    checkpoint_frequency: int = 10_000,
) -> LeagueTrainingConfig:
    return LeagueTrainingConfig(
        agent=AgentConfig(agent_mode="SAC", agent_filename="agent"),
        replay_buffer=ReplayBufferConfig(buffer_name=buffer_name, buffer_size=32),
        batch_size=1,
        optimize=False,
        n_trials=1,
        warmup_steps=warmup_steps,
        timesteps=timesteps,
        train_frequency=train_frequency,
        checkpoint_frequency=checkpoint_frequency,
        action_repeats=1,
        num_workers=1,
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
        eval_frequency=eval_frequency,
        enable_main_exploiter=True,
        enable_league_exploiter=True,
        disable_snapshots=True,
    )


def _cleanup_train_league_state() -> None:
    """Remove function-level state set by train_league (eval/checkpoint tracking)."""
    for attr in ("_last_eval_step", "_last_checkpoint_step"):
        if hasattr(train_league, attr):
            delattr(train_league, attr)


# ============================================================================
# Tests
# ============================================================================


class TestTrainLeagueBasic:
    """Basic training loop behavior."""

    def setup_method(self) -> None:
        _cleanup_train_league_state()

    def test_single_worker_collects_experience(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Each episode adds transitions to the correct replay buffer."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        config = _make_config(timesteps=1)
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)
        buf = DummyReplayBuffer("buf1")

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=None,
        )

        assert len(buf.added_states) == 1
        assert buf.added_states[0] == 1

    def test_warmup_gates_training(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No training_step is called until warmup_steps is exceeded."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        config = _make_config(timesteps=1, warmup_steps=9999)
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)
        buf = DummyReplayBuffer("buf1")

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=None,
        )

        # Experience is still collected...
        assert len(buf.added_states) == 1
        # ...but no training happened
        assert agent.trained_batches == []

    def test_missing_replay_buffer_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """ValueError is raised when replay_buffers is missing a buffer for a worker."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        config = _make_config(timesteps=1)
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)

        with pytest.raises(ValueError, match="Missing replay buffer"):
            train_league(
                orchestrator=orch,
                main_worker=worker,
                exploiter_workers=[],
                main_agent_id=1,
                main_exploiter_id=None,
                league_exploiter_id=None,
                config=config,
                replay_buffers={},  # no buffer for agent 1
                evaluator=None,
            )


class TestTrainLeagueTrainingDispatch:
    """Training step dispatch: standard vs prioritized buffer."""

    def setup_method(self) -> None:
        _cleanup_train_league_state()

    def test_standard_buffer_training(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Standard buffer path: sample_batch returns batch directly, no priority updates."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        config = _make_config(timesteps=1, warmup_steps=0, buffer_name="STANDARD")
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)
        buf = DummyReplayBuffer("buf1")

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=None,
        )

        assert len(agent.trained_batches) >= 1
        assert buf.updated_priorities == []  # no priority updates for standard buffer

    def test_prioritized_buffer_training(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Prioritized buffer path: sample returns (batch, idxs, weights), priorities updated."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        config = _make_config(timesteps=1, warmup_steps=0, buffer_name="PRIORITIZED")
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)
        buf = PrioritizedDummyReplayBuffer("pbuf")

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=None,
        )

        assert len(agent.trained_batches) >= 1
        assert len(buf.updated_priorities) >= 1  # priorities were updated

    def test_train_frequency_controls_num_train_steps(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Higher train_frequency means fewer training steps per episode."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        # steps=10, train_frequency=5 => num_train_steps = max(1, 10//5) = 2
        config = _make_config(timesteps=10, warmup_steps=0, train_frequency=5)
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=10)
        buf = DummyReplayBuffer("buf1")

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=None,
        )

        # 1 episode, 10 steps, train_frequency=5 → 2 training steps
        assert len(agent.trained_batches) == 2


class TestTrainLeagueWandbLogging:
    """W&B logging behavior."""

    def setup_method(self) -> None:
        _cleanup_train_league_state()

    def test_loggable_role_logs_episode_metrics(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Loggable roles (main_agent etc.) produce wandb.log calls with episode metrics."""
        logged = []
        monkeypatch.setattr(wandb, "log", lambda d, **kw: logged.append(d))
        config = _make_config(timesteps=1, warmup_steps=0)
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)
        buf = DummyReplayBuffer("buf1")

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=None,
        )

        # Should have at least one log with episode_score
        episode_logs = [d for d in logged if "main_agent/episode_score" in d]
        assert len(episode_logs) >= 1

    def test_non_loggable_role_does_not_log(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Non-loggable roles (e.g. 'snapshot') do not produce episode metric logs."""
        logged = []
        monkeypatch.setattr(wandb, "log", lambda d, **kw: logged.append(d))
        config = _make_config(timesteps=1, warmup_steps=9999)
        agent = DummyAgent("snapshot_agent")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="snapshot", steps=1)
        buf = DummyReplayBuffer("buf1")

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=None,
        )

        episode_logs = [d for d in logged if "snapshot/episode_score" in d]
        assert episode_logs == []

    def test_snapshot_taken_logs_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When a snapshot is taken, a snapshots/count log is emitted."""
        logged = []
        monkeypatch.setattr(wandb, "log", lambda d, **kw: logged.append(d))
        config = _make_config(timesteps=1, warmup_steps=9999)
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1, snapshot_taken=True)
        buf = DummyReplayBuffer("buf1")

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=None,
        )

        snapshot_logs = [d for d in logged if "snapshots/count" in d]
        assert len(snapshot_logs) >= 1


class TestTrainLeagueExploiterReset:
    """MainExploiter reset flow."""

    def setup_method(self) -> None:
        _cleanup_train_league_state()

    def test_exploiter_reset_copies_main_weights(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When exploiter reset triggers, exploiter copies weights from main agent."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        config = _make_config(timesteps=2, warmup_steps=9999)

        main_agent = DummyAgent("main")
        exploiter_agent = DummyAgent("exploiter")
        pool = DummyOpponentPool({1: main_agent, 2: exploiter_agent})
        orch = DummyOrchestrator(pool)

        main_worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)
        exploit_worker = DummyWorker(agent_id=2, role_name="main_exploiter", steps=1, should_reset=True)
        buf_main = DummyReplayBuffer("main_buf")
        buf_expl = DummyReplayBuffer("expl_buf")

        train_league(
            orchestrator=orch,
            main_worker=main_worker,
            exploiter_workers=[exploit_worker],
            main_agent_id=1,
            main_exploiter_id=2,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf_main, 2: buf_expl},
            evaluator=None,
        )

        # After reset, exploiter should have copied main's weights
        assert "copy_of_main" in exploiter_agent.name

    def test_exploiter_reset_clears_buffer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When exploiter resets, its replay buffer is cleared."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        config = _make_config(timesteps=2, warmup_steps=9999)

        main_agent = DummyAgent("main")
        exploiter_agent = DummyAgent("exploiter")
        pool = DummyOpponentPool({1: main_agent, 2: exploiter_agent})
        orch = DummyOrchestrator(pool)

        main_worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)
        exploit_worker = DummyWorker(agent_id=2, role_name="main_exploiter", steps=1, should_reset=True)
        buf_expl = DummyReplayBuffer("expl_buf")

        train_league(
            orchestrator=orch,
            main_worker=main_worker,
            exploiter_workers=[exploit_worker],
            main_agent_id=1,
            main_exploiter_id=2,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: DummyReplayBuffer("main_buf"), 2: buf_expl},
            evaluator=None,
        )

        assert buf_expl.cleared is True

    def test_exploiter_reset_calls_evaluator_update(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When exploiter resets, evaluator.update_exploiter is called with the agent."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        config = _make_config(timesteps=2, warmup_steps=9999)

        main_agent = DummyAgent("main")
        exploiter_agent = DummyAgent("exploiter")
        pool = DummyOpponentPool({1: main_agent, 2: exploiter_agent})
        orch = DummyOrchestrator(pool)

        main_worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)
        exploit_worker = DummyWorker(agent_id=2, role_name="main_exploiter", steps=1, should_reset=True)
        evaluator = DummyLeagueEvaluator()

        train_league(
            orchestrator=orch,
            main_worker=main_worker,
            exploiter_workers=[exploit_worker],
            main_agent_id=1,
            main_exploiter_id=2,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: DummyReplayBuffer("m"), 2: DummyReplayBuffer("e")},
            evaluator=evaluator,
        )

        assert len(evaluator.update_exploiter_calls) >= 1

    def test_exploiter_reset_resets_reward_normalizer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """After exploiter reset, its reward normalizer is a fresh instance."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        config = _make_config(timesteps=2, warmup_steps=9999)

        main_agent = DummyAgent("main")
        exploiter_agent = DummyAgent("exploiter")
        old_normalizer = exploiter_agent._reward_normalizer
        pool = DummyOpponentPool({1: main_agent, 2: exploiter_agent})
        orch = DummyOrchestrator(pool)

        main_worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)
        exploit_worker = DummyWorker(agent_id=2, role_name="main_exploiter", steps=1, should_reset=True)

        train_league(
            orchestrator=orch,
            main_worker=main_worker,
            exploiter_workers=[exploit_worker],
            main_agent_id=1,
            main_exploiter_id=2,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: DummyReplayBuffer("m"), 2: DummyReplayBuffer("e")},
            evaluator=None,
        )

        # The normalizer should have been replaced with a new instance
        assert exploiter_agent._reward_normalizer is not old_normalizer


class TestTrainLeagueEvaluation:
    """Evaluation and checkpoint logic."""

    def setup_method(self) -> None:
        _cleanup_train_league_state()

    def test_evaluation_triggered_after_frequency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Evaluator.evaluate_all is called when total_steps >= eval_frequency and past warmup."""
        logged = []
        monkeypatch.setattr(wandb, "log", lambda d, **kw: logged.append(d))
        # eval_frequency=1 so evaluation triggers on first iteration
        config = _make_config(timesteps=5, warmup_steps=0, eval_frequency=1)
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=5)
        buf = DummyReplayBuffer("buf1")
        evaluator = DummyLeagueEvaluator()

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=evaluator,
        )

        assert len(evaluator.evaluate_all_calls) >= 1
        # Eval metrics should appear in wandb logs
        eval_logs = [d for d in logged if "eval/step" in d]
        assert len(eval_logs) >= 1

    def test_no_evaluation_during_warmup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Evaluator is NOT called when still in warmup."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        config = _make_config(timesteps=1, warmup_steps=9999, eval_frequency=1)
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)
        buf = DummyReplayBuffer("buf1")
        evaluator = DummyLeagueEvaluator()

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=evaluator,
        )

        assert len(evaluator.evaluate_all_calls) == 0

    def test_checkpoint_saved_after_frequency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Checkpoint is saved when total_steps >= checkpoint_frequency and past warmup."""
        monkeypatch.setattr(wandb, "log", lambda *a, **kw: None)
        config = _make_config(timesteps=5, warmup_steps=0, checkpoint_frequency=1)
        agent = DummyAgent("main")
        saved = []
        agent.save_checkpoint_without_eval = lambda **kw: saved.append(kw)
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=5)
        buf = DummyReplayBuffer("buf1")

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=None,
        )

        assert len(saved) >= 1

    def test_entropy_diagnostics_logged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When agent has get_entropy_diagnostics, those metrics are included in eval logs."""
        logged = []
        monkeypatch.setattr(wandb, "log", lambda d, **kw: logged.append(d))
        config = _make_config(timesteps=5, warmup_steps=0, eval_frequency=1)
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        orch = DummyOrchestrator(pool)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=5)
        buf = DummyReplayBuffer("buf1")
        evaluator = DummyLeagueEvaluator()

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=evaluator,
        )

        # Find the eval log that was logged to wandb
        eval_logs = [d for d in logged if "eval/entropy/alpha" in d]
        assert len(eval_logs) >= 1


class TestTrainLeagueEloLogging:
    """ELO score logging every 100 episodes."""

    def setup_method(self) -> None:
        _cleanup_train_league_state()

    def test_elo_logged_at_100_episodes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """ELO scores are logged when total_episodes is a multiple of 100."""
        logged = []
        monkeypatch.setattr(wandb, "log", lambda d, **kw: logged.append(d))

        # Need exactly 100 episodes: use 100 steps with 1-step episodes
        config = _make_config(timesteps=100, warmup_steps=9999)
        agent = DummyAgent("main")
        pool = DummyOpponentPool({1: agent})
        matchmaker = DummyMatchmaker()
        matchmaker.get_elo_scorer().add_agent(1)
        orch = DummyOrchestrator(pool, matchmaker)
        worker = DummyWorker(agent_id=1, role_name="main_agent", steps=1)
        buf = DummyReplayBuffer("buf1")

        train_league(
            orchestrator=orch,
            main_worker=worker,
            exploiter_workers=[],
            main_agent_id=1,
            main_exploiter_id=None,
            league_exploiter_id=None,
            config=config,
            replay_buffers={1: buf},
            evaluator=None,
        )

        elo_logs = [d for d in logged if "elo/main_agent" in d]
        assert len(elo_logs) >= 1
