from configs.agents import AgentConfig, SACAgentConfig, TD3AgentConfig
from configs.training import TrainingConfig


def create_agent_config(agent_type: str, training_configs: TrainingConfig) -> AgentConfig:
    """Utility factory method to create agent configs

    Args:
            agent_type (str): Type of agent
            training_configs (TrainingConfig): Training configs from CLI Parser

    Raises:
            ValueError: If the agent type is unsupported

    Returns:
            AgentConfig: The created agent configuration
    """
    if agent_type == "SAC":
        return SACAgentConfig(
            agent_mode="SAC",
            agent_filename="default_sac_agent",
            policy_lr=training_configs.agent.policy_lr,
            critic_lr=training_configs.agent.critic_lr,
            tau=training_configs.agent.tau,
            gamma=training_configs.agent.gamma,
        )
    elif agent_type == "TD3":
        return TD3AgentConfig(
            agent_mode="TD3",
            agent_filename="default_td3_agent",
            policy_lr=training_configs.agent.policy_lr,
            critic_lr=training_configs.agent.critic_lr,
            tau=training_configs.agent.tau,
            gamma=training_configs.agent.gamma,
        )
    else:
        raise ValueError(f"Unsupported agent type: {agent_type}")
