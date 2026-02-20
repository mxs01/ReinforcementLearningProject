"""
Shared fixtures for agent unit tests.
"""

import numpy as np
import pytest
import torch

from agents.A_TD3 import ATD3Agent
from agents.distributional_SAC import DistributionalSAC
from agents.SAC import SACAgent
from agents.TD3 import TD3Agent
from configs.agents import SACAgentConfig, TD3AgentConfig, A_TD3AgentConfig, DistributionalSACAgentConfig


STATE_DIM = (18,)
ACTION_DIM = (4,)


@pytest.fixture(scope="function")
def sac_config() -> SACAgentConfig:
    """Minimal SAC configuration for testing."""
    return SACAgentConfig(
        agent_mode="SAC",
        agent_filename="test_sac",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
        lr_warmup_steps=0,
    )


@pytest.fixture(scope="function")
def sac_config_auto_alpha() -> SACAgentConfig:
    """SAC config with auto alpha enabled."""
    return SACAgentConfig(
        agent_mode="SAC",
        agent_filename="test_sac",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
        auto_alpha=True,
        alpha_init=0.5,
        alpha_lr=1e-4,
        lr_warmup_steps=0,
    )


@pytest.fixture(scope="function")
def sac_config_fixed_alpha() -> SACAgentConfig:
    """SAC config with fixed alpha."""
    return SACAgentConfig(
        agent_mode="SAC",
        agent_filename="test_sac",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
        auto_alpha=False,
        alpha=0.2,
        lr_warmup_steps=0,
    )


@pytest.fixture(scope="function")
def td3_config() -> TD3AgentConfig:
    """Minimal TD3 configuration for testing."""
    return TD3AgentConfig(
        agent_mode="TD3",
        agent_filename="test_td3",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
        exploration_noise=0.1,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_update_freq=2,
        lr_warmup_steps=0,
    )


@pytest.fixture(scope="function")
def a_td3_config() -> A_TD3AgentConfig:
    """Minimal A-TD3 configuration for testing."""
    return A_TD3AgentConfig(
        agent_mode="A_TD3",
        agent_filename="test_a_td3",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
        exploration_noise=0.1,
        policy_noise=0.2,
        noise_clip=0.5,
        update_frequency=2,
        adaptive_weights_actor=True,
        adaptive_weights_critic=True,
        lr_warmup_steps=0,
    )


@pytest.fixture(scope="function")
def dist_sac_config() -> DistributionalSACAgentConfig:
    """Minimal Distributional SAC configuration for testing."""
    return DistributionalSACAgentConfig(
        agent_mode="DISTRIBUTIONAL_SAC",
        agent_filename="test_dist_sac",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
        num_quantiles=8,
        lr_warmup_steps=0,
    )


@pytest.fixture(scope="function")
def dist_sac_power_config() -> DistributionalSACAgentConfig:
    """Distributional SAC with power risk distortion (risk-seeking)."""
    return DistributionalSACAgentConfig(
        agent_mode="DISTRIBUTIONAL_SAC",
        agent_filename="test_dist_sac_power",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
        num_quantiles=8,
        lr_warmup_steps=0,
        risk_distortion="power",
        risk_param=2.0,
    )


@pytest.fixture(scope="function")
def dist_sac_cvar_config() -> DistributionalSACAgentConfig:
    """Distributional SAC with upper CVaR risk distortion."""
    return DistributionalSACAgentConfig(
        agent_mode="DISTRIBUTIONAL_SAC",
        agent_filename="test_dist_sac_cvar",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
        num_quantiles=8,
        lr_warmup_steps=0,
        risk_distortion="cvar",
        risk_param=0.5,
    )


@pytest.fixture(scope="function")
def dist_sac_wang_config() -> DistributionalSACAgentConfig:
    """Distributional SAC with Wang transform risk distortion."""
    return DistributionalSACAgentConfig(
        agent_mode="DISTRIBUTIONAL_SAC",
        agent_filename="test_dist_sac_wang",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
        num_quantiles=8,
        lr_warmup_steps=0,
        risk_distortion="wang",
        risk_param=0.5,
    )


@pytest.fixture(scope="function")
def dist_sac_schedule_config() -> DistributionalSACAgentConfig:
    """Distributional SAC with power distortion and scheduling enabled."""
    return DistributionalSACAgentConfig(
        agent_mode="DISTRIBUTIONAL_SAC",
        agent_filename="test_dist_sac_schedule",
        policy_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
        num_quantiles=8,
        lr_warmup_steps=0,
        risk_distortion="power",
        risk_param=2.0,
        risk_schedule=True,
        risk_schedule_steps=100,
    )


@pytest.fixture(scope="function")
def sac_agent(sac_config: SACAgentConfig) -> SACAgent:
    """SAC agent for testing."""
    return SACAgent(
        agent_config=sac_config,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        train_env=None,
        eval_env=None,
    )


@pytest.fixture(scope="function")
def td3_agent(td3_config: TD3AgentConfig) -> TD3Agent:
    """TD3 agent for testing."""
    return TD3Agent(
        agent_config=td3_config,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        train_env=None,
        eval_env=None,
    )


@pytest.fixture(scope="function")
def a_td3_agent(a_td3_config: A_TD3AgentConfig) -> ATD3Agent:
    """A-TD3 agent for testing (no global network)."""
    return ATD3Agent(
        agent_config=a_td3_config,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        train_env=None,
        eval_env=None,
        global_network=None,
    )


@pytest.fixture(scope="function")
def dist_sac_agent(dist_sac_config: DistributionalSACAgentConfig) -> DistributionalSAC:
    """Distributional SAC agent for testing."""
    return DistributionalSAC(
        agent_config=dist_sac_config,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        train_env=None,
        eval_env=None,
    )


@pytest.fixture(scope="function")
def dist_sac_power_agent(dist_sac_power_config: DistributionalSACAgentConfig) -> DistributionalSAC:
    """Distributional SAC agent with power risk distortion."""
    return DistributionalSAC(
        agent_config=dist_sac_power_config,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        train_env=None,
        eval_env=None,
    )


@pytest.fixture(scope="function")
def dist_sac_cvar_agent(dist_sac_cvar_config: DistributionalSACAgentConfig) -> DistributionalSAC:
    """Distributional SAC agent with CVaR risk distortion."""
    return DistributionalSAC(
        agent_config=dist_sac_cvar_config,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        train_env=None,
        eval_env=None,
    )


@pytest.fixture(scope="function")
def dist_sac_wang_agent(dist_sac_wang_config: DistributionalSACAgentConfig) -> DistributionalSAC:
    """Distributional SAC agent with Wang transform risk distortion."""
    return DistributionalSAC(
        agent_config=dist_sac_wang_config,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        train_env=None,
        eval_env=None,
    )


@pytest.fixture(scope="function")
def dist_sac_schedule_agent(dist_sac_schedule_config: DistributionalSACAgentConfig) -> DistributionalSAC:
    """Distributional SAC agent with risk scheduling enabled."""
    return DistributionalSAC(
        agent_config=dist_sac_schedule_config,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        train_env=None,
        eval_env=None,
    )


@pytest.fixture(scope="function")
def random_batch() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a random batch of experiences for training tests."""
    batch_size = 32
    states = np.random.randn(batch_size, STATE_DIM[0]).astype(np.float32)
    actions = np.random.randn(batch_size, ACTION_DIM[0]).astype(np.float32)
    rewards = np.random.randn(batch_size, 1).astype(np.float32)
    next_states = np.random.randn(batch_size, STATE_DIM[0]).astype(np.float32)
    dones = np.random.randint(0, 2, (batch_size, 1)).astype(np.float32)
    return (states, actions, rewards, next_states, dones)


@pytest.fixture(scope="function")
def random_batch_tensors(
    random_batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert random batch to tensors."""
    states, actions, rewards, next_states, dones = random_batch
    return (
        torch.tensor(states),
        torch.tensor(actions),
        torch.tensor(rewards),
        torch.tensor(next_states),
        torch.tensor(dones),
    )
