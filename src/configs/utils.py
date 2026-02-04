from configs.agents import AgentConfig, SACAgentConfig, TD3AgentConfig


def create_agent_config(agent_type: str, **kwargs: dict) -> AgentConfig:
    """Utility factory method to create agent configs

    Args:
            agent_type (str): Type of agent

    Raises:
            ValueError: If the agent type is unsupported

    Returns:
            AgentConfig: The created agent configuration
    """
    if agent_type == "SAC":
        return SACAgentConfig(
            agent_mode="SAC",
            agent_filename=kwargs.get("agent_filename", "default_sac_agent"),
            policy_lr=kwargs.get("policy_lr"),
            critic_lr=kwargs.get("critic_lr"),
            tau=kwargs.get("tau"),
            gamma=kwargs.get("gamma"),
        )
    elif agent_type == "TD3":
        return TD3AgentConfig(
            agent_mode="TD3",
            agent_filename=kwargs.get("agent_filename", "default_td3_agent"),
            policy_lr=kwargs.get("policy_lr"),
            critic_lr=kwargs.get("critic_lr"),
            tau=kwargs.get("tau"),
            gamma=kwargs.get("gamma"),
        )
    else:
        raise ValueError(f"Unsupported agent type: {agent_type}")
