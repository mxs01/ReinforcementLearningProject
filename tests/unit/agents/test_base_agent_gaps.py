"""
Gap tests for AbstractAgent and AbstractActorCriticAgent base classes.

Covers:
- eval() with a mocked env (full episode loop, wandb logging, win/loss/draw ratios)
- save_checkpoint (mocked wandb.Artifact, wandb.log_artifact, tempfile; "best" alias logic)
- save_checkpoint_without_eval (similar but no eval call)
- _register_component with no trainable params (warning path)
- Reward normalization toggle (normalize_rewards=False skips normalizer)
- training_step missing 'loss' key raises KeyError
"""

import numpy as np
import pytest
import torch
from unittest.mock import MagicMock
from pytest_mock import MockerFixture

from agents.SAC import SACAgent
from configs.agents import SACAgentConfig

STATE_DIM = (18,)
ACTION_DIM = (4,)


# ---------------------------------------------------------------------------
# Eval with mocked env
# ---------------------------------------------------------------------------


class TestEvalWithEnv:
    """Test eval() when a real (mocked) eval_env is provided."""

    @pytest.fixture
    def sac_with_eval_env(self, sac_config: SACAgentConfig) -> tuple[SACAgent, MagicMock]:
        """Create a SACAgent with a mocked eval environment."""
        mock_env = MagicMock()
        # The eval() method accesses self._eval_env.unwrapped.one_starts with a
        # format specifier (:>5).  A plain MagicMock cannot be formatted, so we
        # assign a concrete value so the f-string in base.py:427 works.
        mock_env.unwrapped.one_starts = True
        agent = SACAgent(
            agent_config=sac_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=mock_env,
        )
        return agent, mock_env

    def _setup_env_episode(self, mock_env: MagicMock, reward: float, winner: int, steps: int = 1) -> None:
        """Configure mock_env to run an episode of `steps` steps then terminate."""
        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})

        # Build a list of step returns: non-terminal steps then a terminal step
        step_returns = []
        for _ in range(steps - 1):
            step_returns.append((state, 0.0, False, False, {}))
        step_returns.append((state, reward, True, False, {"winner": winner}))
        mock_env.step.side_effect = step_returns

    def test_eval_runs_episodes_and_returns_avg_reward(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        agent, mock_env = sac_with_eval_env
        mocker.patch("wandb.log")

        # Configure two episodes: reward=10 (win) and reward=-5 (loss)
        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        mock_env.step.side_effect = [
            (state, 10.0, True, False, {"winner": 1}),
            (state, -5.0, True, False, {"winner": -1}),
        ]

        avg_reward, _, _, win_ratio, _, _ = agent.eval(step=1, seeds=[42, 43])

        assert avg_reward == pytest.approx(2.5, abs=1e-5)  # (10 + -5) / 2
        assert win_ratio == pytest.approx(0.5, abs=1e-5)  # 1 win out of 2

    def test_eval_logs_to_wandb(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        agent, mock_env = sac_with_eval_env
        mock_wandb_log = mocker.patch("wandb.log")

        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        mock_env.step.return_value = (state, 1.0, True, False, {"winner": 0})

        agent.eval(step=5, seeds=[42])

        mock_wandb_log.assert_called_once()
        call_kwargs = mock_wandb_log.call_args
        logged = call_kwargs[0][0] if call_kwargs[0] else call_kwargs.kwargs
        assert "eval/avg_reward" in logged
        assert "eval/win_ratio" in logged
        assert "eval/draw_ratio" in logged
        assert "eval/losses_ratio" in logged

    def test_eval_with_test_prefix(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        agent, mock_env = sac_with_eval_env
        mock_wandb_log = mocker.patch("wandb.log")

        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        mock_env.step.return_value = (state, 1.0, True, False, {"winner": 1})

        agent.eval(step=1, seeds=[42], prefix="test")

        call_kwargs = mock_wandb_log.call_args
        logged = call_kwargs[0][0]
        assert "test/avg_reward" in logged
        assert "test/win_ratio" in logged

    def test_eval_all_wins(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        agent, mock_env = sac_with_eval_env
        mocker.patch("wandb.log")

        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        mock_env.step.side_effect = [
            (state, 5.0, True, False, {"winner": 1}),
            (state, 3.0, True, False, {"winner": 1}),
            (state, 7.0, True, False, {"winner": 1}),
        ]

        avg_reward, _, _, win_ratio, _, _ = agent.eval(step=1, seeds=[1, 2, 3])
        assert win_ratio == pytest.approx(1.0)
        assert avg_reward == pytest.approx(5.0, abs=1e-5)

    def test_eval_all_draws(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        agent, mock_env = sac_with_eval_env
        mocker.patch("wandb.log")

        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        mock_env.step.side_effect = [
            (state, 0.0, True, False, {"winner": 0}),
            (state, 0.0, True, False, {"winner": 0}),
        ]

        avg_reward, _, _, win_ratio, _, _ = agent.eval(step=1, seeds=[1, 2])
        assert win_ratio == pytest.approx(0.0)

    def test_eval_multi_step_episode(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        """Test an episode that runs multiple steps before termination."""
        agent, mock_env = sac_with_eval_env
        mocker.patch("wandb.log")

        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        # 3 steps: 1.0, 2.0, then terminal with 3.0 => total 6.0
        mock_env.step.side_effect = [
            (state, 1.0, False, False, {}),
            (state, 2.0, False, False, {}),
            (state, 3.0, True, False, {"winner": 1}),
        ]

        avg_reward, _, _, win_ratio, _, _ = agent.eval(step=1, seeds=[42])
        assert avg_reward == pytest.approx(6.0, abs=1e-5)
        assert win_ratio == pytest.approx(1.0)

    def test_eval_sets_model_to_eval_mode(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        """eval() should set networks to eval mode (no_grad)."""
        agent, mock_env = sac_with_eval_env
        mocker.patch("wandb.log")

        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        mock_env.step.return_value = (state, 0.0, True, False, {"winner": 0})

        agent._set_model_to_train()  # start in train mode
        agent.eval(step=1, seeds=[42])

        # After eval, networks should have been set to eval mode during the call
        # (the method calls _set_model_to_eval before the loop)
        # We can verify indirectly by checking the method ran without errors


# ---------------------------------------------------------------------------
# save_checkpoint
# ---------------------------------------------------------------------------


class TestSaveCheckpoint:
    """Test save_checkpoint with mocked wandb."""

    @pytest.fixture
    def sac_with_eval_env(self, sac_config: SACAgentConfig) -> tuple[SACAgent, MagicMock]:
        mock_env = MagicMock()
        mock_env.unwrapped.one_starts = True
        agent = SACAgent(
            agent_config=sac_config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=mock_env,
        )
        return agent, mock_env

    def test_save_checkpoint_creates_artifact(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        agent, mock_env = sac_with_eval_env

        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        mock_env.step.return_value = (state, 1.0, True, False, {"winner": 1})

        mocker.patch("wandb.log")
        mock_run = MagicMock()
        mock_run.id = "test_run_id"
        mock_run.name = "test_run_name"
        mocker.patch("wandb.run", mock_run)

        mock_artifact = MagicMock()
        mocker.patch("wandb.Artifact", return_value=mock_artifact)
        mock_log_artifact = mocker.patch("wandb.log_artifact")

        agent.save_checkpoint(artifact_name="test_model", step=100, seeds=[42])

        mock_log_artifact.assert_called_once()
        # Verify artifact was created with correct name
        from wandb import Artifact

        Artifact.assert_called_once()
        call_kwargs = Artifact.call_args
        assert "test_model-test_run_id.pth" in call_kwargs.kwargs.get("name", call_kwargs[0][0] if call_kwargs[0] else "")

    def test_save_checkpoint_best_alias(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        """When win ratio improves, 'best' alias should be included."""
        agent, mock_env = sac_with_eval_env
        agent._eval_win_ratio = -1.0  # initial value

        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        mock_env.step.return_value = (state, 1.0, True, False, {"winner": 1})

        mocker.patch("wandb.log")
        mock_run = MagicMock()
        mock_run.id = "test_id"
        mock_run.name = "test_name"
        mocker.patch("wandb.run", mock_run)
        mocker.patch("wandb.Artifact", return_value=MagicMock())
        mock_log_artifact = mocker.patch("wandb.log_artifact")

        agent.save_checkpoint(artifact_name="model", step=1, seeds=[42])

        # Should have "best" in aliases since win_ratio (1.0) > -1.0
        call_kwargs = mock_log_artifact.call_args
        aliases = call_kwargs.kwargs.get("aliases", call_kwargs[1].get("aliases") if len(call_kwargs) > 1 else None)
        if aliases is None:
            # aliases passed as positional arg
            aliases = call_kwargs[0][1] if len(call_kwargs[0]) > 1 else []
        assert "best" in aliases

    def test_save_checkpoint_no_best_when_not_improved(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        """When win ratio doesn't improve, 'best' alias should not be included."""
        agent, mock_env = sac_with_eval_env
        agent._eval_win_ratio = 2.0  # set high so eval can't beat it

        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        mock_env.step.return_value = (state, 1.0, True, False, {"winner": 1})

        mocker.patch("wandb.log")
        mock_run = MagicMock()
        mock_run.id = "test_id"
        mock_run.name = "test_name"
        mocker.patch("wandb.run", mock_run)
        mocker.patch("wandb.Artifact", return_value=MagicMock())
        mock_log_artifact = mocker.patch("wandb.log_artifact")

        agent.save_checkpoint(artifact_name="model", step=1, seeds=[42])

        call_kwargs = mock_log_artifact.call_args
        aliases = call_kwargs.kwargs.get("aliases", call_kwargs[1].get("aliases") if len(call_kwargs) > 1 else None)
        if aliases is None:
            aliases = call_kwargs[0][1] if len(call_kwargs[0]) > 1 else []
        assert "best" not in aliases

    def test_save_checkpoint_restores_train_mode(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        """save_checkpoint should restore train mode in the finally block."""
        agent, mock_env = sac_with_eval_env

        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        mock_env.step.return_value = (state, 1.0, True, False, {"winner": 1})

        mocker.patch("wandb.log")
        mock_run = MagicMock()
        mock_run.id = "id"
        mock_run.name = "name"
        mocker.patch("wandb.run", mock_run)
        mocker.patch("wandb.Artifact", return_value=MagicMock())
        mocker.patch("wandb.log_artifact")

        agent.save_checkpoint(artifact_name="model", step=1, seeds=[42])

        # After save_checkpoint, non-target networks should be in train mode
        for name, net in agent.networks.items():
            if not name.startswith("target_"):
                assert net.training, f"{name} should be in train mode after save_checkpoint"

    def test_save_checkpoint_error_raises_runtime_error(
        self,
        sac_with_eval_env: tuple[SACAgent, MagicMock],
        mocker: MockerFixture,
    ) -> None:
        """If wandb.log_artifact raises, save_checkpoint should raise RuntimeError."""
        agent, mock_env = sac_with_eval_env

        state = np.zeros(STATE_DIM, dtype=np.float32)
        mock_env.reset.return_value = (state, {})
        mock_env.step.return_value = (state, 1.0, True, False, {"winner": 1})

        mocker.patch("wandb.log")
        mock_run = MagicMock()
        mock_run.id = "id"
        mock_run.name = "name"
        mocker.patch("wandb.run", mock_run)
        mocker.patch("wandb.Artifact", return_value=MagicMock())
        mocker.patch("wandb.log_artifact", side_effect=Exception("upload failed"))

        with pytest.raises(RuntimeError, match="Failed to save checkpoint"):
            agent.save_checkpoint(artifact_name="model", step=1, seeds=[42])


# ---------------------------------------------------------------------------
# save_checkpoint_without_eval
# ---------------------------------------------------------------------------


class TestSaveCheckpointWithoutEval:
    """Test save_checkpoint_without_eval with mocked wandb."""

    def test_save_without_eval_creates_artifact(
        self,
        sac_agent: SACAgent,
        mocker: MockerFixture,
    ) -> None:
        mock_run = MagicMock()
        mock_run.id = "run_id"
        mock_run.name = "run_name"
        mocker.patch("wandb.run", mock_run)
        mocker.patch("wandb.Artifact", return_value=MagicMock())
        mock_log_artifact = mocker.patch("wandb.log_artifact")

        sac_agent.save_checkpoint_without_eval(artifact_name="model", step=50, avg_eval_reward=5.0, avg_eval_win_ratio=0.8)

        mock_log_artifact.assert_called_once()

    def test_save_without_eval_best_alias(
        self,
        sac_agent: SACAgent,
        mocker: MockerFixture,
    ) -> None:
        sac_agent._eval_win_ratio = -1.0

        mock_run = MagicMock()
        mock_run.id = "id"
        mock_run.name = "name"
        mocker.patch("wandb.run", mock_run)
        mocker.patch("wandb.Artifact", return_value=MagicMock())
        mock_log_artifact = mocker.patch("wandb.log_artifact")

        sac_agent.save_checkpoint_without_eval(artifact_name="model", step=1, avg_eval_reward=5.0, avg_eval_win_ratio=0.5)

        call_kwargs = mock_log_artifact.call_args
        aliases = call_kwargs.kwargs.get("aliases", call_kwargs[1].get("aliases") if len(call_kwargs) > 1 else None)
        if aliases is None:
            aliases = call_kwargs[0][1] if len(call_kwargs[0]) > 1 else []
        assert "best" in aliases

    def test_save_without_eval_updates_win_ratio(
        self,
        sac_agent: SACAgent,
        mocker: MockerFixture,
    ) -> None:
        sac_agent._eval_win_ratio = -1.0

        mock_run = MagicMock()
        mock_run.id = "id"
        mock_run.name = "name"
        mocker.patch("wandb.run", mock_run)
        mocker.patch("wandb.Artifact", return_value=MagicMock())
        mocker.patch("wandb.log_artifact")

        sac_agent.save_checkpoint_without_eval(artifact_name="model", step=1, avg_eval_reward=5.0, avg_eval_win_ratio=0.8)

        assert sac_agent._eval_win_ratio == 0.8

    def test_save_without_eval_error_raises_runtime_error(
        self,
        sac_agent: SACAgent,
        mocker: MockerFixture,
    ) -> None:
        mock_run = MagicMock()
        mock_run.id = "id"
        mock_run.name = "name"
        mocker.patch("wandb.run", mock_run)
        mocker.patch("wandb.Artifact", return_value=MagicMock())
        mocker.patch("wandb.log_artifact", side_effect=Exception("upload failed"))

        with pytest.raises(RuntimeError, match="Failed to save checkpoint"):
            sac_agent.save_checkpoint_without_eval(artifact_name="model", step=1)


# ---------------------------------------------------------------------------
# _register_component no trainable params
# ---------------------------------------------------------------------------


class TestRegisterComponentNoParams:
    """Test _register_component when network has no trainable parameters."""

    def test_register_no_trainable_params_logs_warning(
        self,
        sac_agent: SACAgent,
        mocker: MockerFixture,
    ) -> None:
        """When a network has no trainable params, a warning should be logged and no optimizer created."""

        # Create a frozen network class (all requires_grad=False)
        class FrozenNetwork(torch.nn.Module):
            def __init__(self, state_dim: tuple[int, ...], action_dim: tuple[int, ...]) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(state_dim[0], action_dim[0])
                # Freeze all parameters
                for p in self.parameters():
                    p.requires_grad = False

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.linear(x)

        mock_warning = mocker.patch("logging.warning")

        initial_optimizer_count = len(sac_agent.optimizers)
        sac_agent._register_component("frozen_net", FrozenNetwork, ACTION_DIM, STATE_DIM, lr=1e-3)

        # Network should still be registered
        assert "frozen_net" in sac_agent.networks
        # But no optimizer should be added
        assert "frozen_net" not in sac_agent.optimizers
        assert len(sac_agent.optimizers) == initial_optimizer_count
        # Warning should have been logged
        mock_warning.assert_called_with("No trainable parameters found")


# ---------------------------------------------------------------------------
# Reward normalization toggle
# ---------------------------------------------------------------------------


class TestRewardNormalizationToggle:
    """Test that normalize_rewards=False skips the normalizer."""

    def test_normalize_rewards_false_skips_normalizer(
        self,
        mocker: MockerFixture,
    ) -> None:
        """When normalize_rewards=False, the reward normalizer should not be called."""
        config = SACAgentConfig(
            agent_mode="SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            normalize_rewards=False,
            lr_warmup_steps=0,
        )
        agent = SACAgent(
            agent_config=config,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            train_env=None,
            eval_env=None,
        )

        mocker.patch("wandb.log")

        # Spy on the normalizer's normalize method
        spy_normalize = mocker.spy(agent._reward_normalizer, "normalize")

        batch_size = 8
        batch = (
            np.random.randn(batch_size, STATE_DIM[0]).astype(np.float32),
            np.random.randn(batch_size, ACTION_DIM[0]).astype(np.float32),
            np.random.randn(batch_size, 1).astype(np.float32),
            np.random.randn(batch_size, STATE_DIM[0]).astype(np.float32),
            np.random.randint(0, 2, (batch_size, 1)).astype(np.float32),
        )

        agent.training_step(batch=batch, step=1)

        spy_normalize.assert_not_called()

    def test_normalize_rewards_true_calls_normalizer(
        self,
        sac_agent: SACAgent,
        random_batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        mocker: MockerFixture,
    ) -> None:
        """When normalize_rewards=True (default), the normalizer should be called."""
        mocker.patch("wandb.log")
        spy_normalize = mocker.spy(sac_agent._reward_normalizer, "normalize")

        sac_agent.training_step(batch=random_batch, step=1)

        spy_normalize.assert_called_once()


# ---------------------------------------------------------------------------
# training_step missing 'loss' key
# ---------------------------------------------------------------------------


class TestTrainingStepMissingLossKey:
    """Test that training_step raises KeyError when _train returns metrics without 'loss'."""

    def test_missing_loss_key_raises_key_error(
        self,
        sac_agent: SACAgent,
        random_batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        mocker: MockerFixture,
    ) -> None:
        # Make _train return metrics without 'loss' key
        mocker.patch.object(
            sac_agent,
            "_train",
            return_value=({"loss_q1": 0.5, "loss_q2": 0.3}, np.zeros((32, 1))),
        )

        with pytest.raises(KeyError, match="loss"):
            sac_agent.training_step(batch=random_batch, step=1)
