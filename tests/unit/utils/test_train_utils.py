"""
Tests for utils.train_utils.train
"""

from unittest.mock import MagicMock, patch


from utils.train_utils import train


def _make_config(
    timesteps: int = 5,
    warmup_steps: int = 0,
    train_frequency: int = 1,
    checkpoint_frequency: int = 100,
    action_repeats: int = 1,
    batch_size: int = 4,
    buffer_name: str = "STANDARD",
) -> MagicMock:
    config = MagicMock()
    config.timesteps = timesteps
    config.warmup_steps = warmup_steps
    config.train_frequency = train_frequency
    config.checkpoint_frequency = checkpoint_frequency
    config.action_repeats = action_repeats
    config.batch_size = batch_size
    config.replay_buffer.buffer_name = buffer_name
    config.agent.agent_mode = "TD3"
    return config


def _make_env(done_at_step: int | None = None) -> MagicMock:
    """Create a mock environment.

    Args:
        done_at_step: If set, the environment signals done on this call index
                      (0-indexed) and not done otherwise.
    """
    env = MagicMock()
    env.reset.return_value = ("state", {})

    step_counter = {"n": 0}

    def step_side_effect(action: object) -> tuple:
        idx = step_counter["n"]
        step_counter["n"] += 1
        done = idx == done_at_step if done_at_step is not None else False
        return ("next_state", 1.0, done, False, {})

    env.step.side_effect = step_side_effect
    return env


def _make_agent() -> MagicMock:
    agent = MagicMock()
    agent.select_action.return_value = ("action", None)
    agent.training_step.return_value = (0.5, [0.1])
    return agent


def _make_replay_buffer(buffer_name: str = "STANDARD") -> MagicMock:
    rb = MagicMock()
    if buffer_name == "STANDARD":
        rb.sample_batch.return_value = ("batch",)
    elif buffer_name == "PRIORITIZED":
        rb.sample_batch.return_value = (("batch",), [0, 1], [1.0, 1.0])
    elif buffer_name == "PER":
        rb.sample_batch.return_value = ("s", "a", "r", "ns", "d", [0, 1])
    return rb


class TestTrain:
    """Tests for the train function."""

    @patch("utils.train_utils.TRAINING_SEEDS", [42])
    def test_basic_training_loop_returns_agent_standard_buffer(self) -> None:
        config = _make_config(timesteps=5, warmup_steps=0)
        env = _make_env()
        agent = _make_agent()
        rb = _make_replay_buffer("STANDARD")

        result = train(env, rb, agent, config, logging_enabled=False)

        assert result is agent
        assert agent.select_action.call_count == 5
        assert rb.add_experience.call_count == 5

    @patch("utils.train_utils.TRAINING_SEEDS", [42])
    def test_prioritized_buffer_path(self) -> None:
        config = _make_config(
            timesteps=5,
            warmup_steps=0,
            buffer_name="PRIORITIZED",
        )
        env = _make_env()
        agent = _make_agent()
        rb = _make_replay_buffer("PRIORITIZED")

        train(env, rb, agent, config, logging_enabled=False)

        # Steps 1..4 are > warmup_steps=0 and step % 1 == 0
        assert agent.training_step.call_count >= 1
        # Priorities should be updated after each training step
        assert rb.update_priorities.call_count == agent.training_step.call_count

    @patch("utils.train_utils.TRAINING_SEEDS", [42])
    def test_per_buffer_path(self) -> None:
        config = _make_config(
            timesteps=5,
            warmup_steps=0,
            buffer_name="PER",
        )
        env = _make_env()
        agent = _make_agent()
        rb = _make_replay_buffer("PER")

        train(env, rb, agent, config, logging_enabled=False)

        assert agent.training_step.call_count >= 1
        assert rb.update_priorities.call_count == agent.training_step.call_count

    @patch("utils.train_utils.TRAINING_SEEDS", [42])
    def test_checkpoint_saving_at_correct_frequency(self) -> None:
        # checkpoint_frequency=3 means save at steps 3 (step>0 and step%3==0)
        config = _make_config(timesteps=7, warmup_steps=10, checkpoint_frequency=3)
        env = _make_env()
        agent = _make_agent()
        rb = _make_replay_buffer("STANDARD")

        train(env, rb, agent, config, logging_enabled=True)

        save_calls = agent.save_checkpoint.call_args_list
        saved_steps = [c.kwargs["step"] for c in save_calls]
        assert 3 in saved_steps
        assert 6 in saved_steps
        assert 0 not in saved_steps

    @patch("utils.train_utils.TRAINING_SEEDS", [42])
    def test_logging_disabled_skips_checkpoint(self) -> None:
        config = _make_config(timesteps=7, warmup_steps=10, checkpoint_frequency=3)
        env = _make_env()
        agent = _make_agent()
        rb = _make_replay_buffer("STANDARD")

        train(env, rb, agent, config, logging_enabled=False)

        agent.save_checkpoint.assert_not_called()

    @patch("utils.train_utils.TRAINING_SEEDS", [42])
    def test_action_repeats_calls_env_step_multiple_times(self) -> None:
        config = _make_config(timesteps=2, warmup_steps=10, action_repeats=3)
        env = MagicMock()
        env.reset.return_value = ("state", {})
        env.step.return_value = ("next_state", 1.0, False, False, {})
        agent = _make_agent()
        rb = _make_replay_buffer("STANDARD")

        train(env, rb, agent, config, logging_enabled=False)

        # 2 timesteps * 3 action_repeats = 6 env.step calls
        assert env.step.call_count == 6

    @patch("utils.train_utils.TRAINING_SEEDS", [42])
    def test_episode_reset_when_done(self) -> None:
        config = _make_config(timesteps=5, warmup_steps=10, action_repeats=1)
        # done at env.step call index 2 (i.e. step=2 in the loop)
        env = _make_env(done_at_step=2)
        agent = _make_agent()
        rb = _make_replay_buffer("STANDARD")

        train(env, rb, agent, config, logging_enabled=False)

        # Initial reset + 1 reset when done=True at step 2
        assert env.reset.call_count == 2
