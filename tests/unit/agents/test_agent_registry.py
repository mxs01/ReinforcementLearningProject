"""
Tests for the agent registry (dynamic discovery and init_agent factory).
"""

import pytest
import torch

from agents.registry import AGENT_REGISTRY, init_agent, transform_dict_to_agent_config
from agents.base import AbstractAgent
from configs.agents import SACAgentConfig, TD3AgentConfig, A_TD3AgentConfig, DistributionalSACAgentConfig

STATE_DIM = (18,)
ACTION_DIM = (4,)


class TestAgentRegistry:
    """Tests for the dynamic agent registry."""

    def test_registry_not_empty(self) -> None:
        assert len(AGENT_REGISTRY) > 0

    def test_registry_contains_sac(self) -> None:
        assert "SAC" in AGENT_REGISTRY

    def test_registry_contains_td3(self) -> None:
        assert "TD3" in AGENT_REGISTRY

    def test_registry_contains_a_td3(self) -> None:
        assert "A_TD3" in AGENT_REGISTRY

    def test_registry_contains_distributional_sac(self) -> None:
        assert "DISTRIBUTIONAL_SAC" in AGENT_REGISTRY

    def test_registry_values_are_agent_subclasses(self) -> None:
        for name, cls in AGENT_REGISTRY.items():
            assert issubclass(cls, AbstractAgent), f"{name} is not a subclass of AbstractAgent"


class TestTransformDictToAgentConfig:
    def test_sac_mode(self) -> None:
        cfg = transform_dict_to_agent_config(
            {
                "agent_mode": "SAC",
                "agent_filename": "test",
                "policy_lr": 3e-4,
                "critic_lr": 3e-4,
                "tau": 0.005,
                "gamma": 0.99,
            }
        )
        assert isinstance(cfg, SACAgentConfig)

    def test_td3_mode(self) -> None:
        cfg = transform_dict_to_agent_config(
            {
                "agent_mode": "TD3",
                "agent_filename": "test",
                "policy_lr": 3e-4,
                "critic_lr": 3e-4,
                "tau": 0.005,
                "gamma": 0.99,
            }
        )
        assert isinstance(cfg, TD3AgentConfig)

    def test_a_td3_mode(self) -> None:
        cfg = transform_dict_to_agent_config(
            {
                "agent_mode": "A_TD3",
                "agent_filename": "test",
                "policy_lr": 3e-4,
                "critic_lr": 3e-4,
                "tau": 0.005,
                "gamma": 0.99,
            }
        )
        assert isinstance(cfg, A_TD3AgentConfig)

    def test_distributional_sac_mode(self) -> None:
        cfg = transform_dict_to_agent_config(
            {
                "agent_mode": "DISTRIBUTIONAL_SAC",
                "agent_filename": "test",
                "policy_lr": 3e-4,
                "critic_lr": 3e-4,
                "tau": 0.005,
                "gamma": 0.99,
            }
        )
        assert isinstance(cfg, DistributionalSACAgentConfig)


class TestInitAgent:
    def test_init_sac_from_config(self) -> None:
        cfg = SACAgentConfig(
            agent_mode="SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            lr_warmup_steps=0,
        )
        agent = init_agent(cfg, STATE_DIM, ACTION_DIM, None, None)
        assert isinstance(agent, AbstractAgent)

    def test_init_td3_from_config(self) -> None:
        cfg = TD3AgentConfig(
            agent_mode="TD3",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            lr_warmup_steps=0,
        )
        agent = init_agent(cfg, STATE_DIM, ACTION_DIM, None, None)
        assert isinstance(agent, AbstractAgent)

    def test_init_from_dict(self) -> None:
        d = {
            "agent_mode": "SAC",
            "agent_filename": "test",
            "policy_lr": 3e-4,
            "critic_lr": 3e-4,
            "tau": 0.005,
            "gamma": 0.99,
            "lr_warmup_steps": 0,
        }
        agent = init_agent(d, STATE_DIM, ACTION_DIM, None, None)
        assert isinstance(agent, AbstractAgent)

    def test_init_unknown_agent_raises(self) -> None:
        cfg = SACAgentConfig(
            agent_mode="NONEXISTENT",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            lr_warmup_steps=0,
        )
        with pytest.raises(ValueError, match="not recognized"):
            init_agent(cfg, STATE_DIM, ACTION_DIM, None, None)

    def test_init_with_checkpoint(self) -> None:
        """init_agent with checkpoint should restore weights."""

        cfg = SACAgentConfig(
            agent_mode="SAC",
            agent_filename="test",
            policy_lr=3e-4,
            critic_lr=3e-4,
            tau=0.005,
            gamma=0.99,
            lr_warmup_steps=0,
        )
        agent1 = init_agent(cfg, STATE_DIM, ACTION_DIM, None, None)
        ckpt = agent1._get_checkpoint_data()
        agent2 = init_agent(cfg, STATE_DIM, ACTION_DIM, None, None, checkpoint=ckpt)

        # After loading checkpoint, weights should match
        for (_, p1), (_, p2) in zip(agent1.networks.named_parameters(), agent2.networks.named_parameters()):
            assert torch.allclose(p1, p2)
