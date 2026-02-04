from configs.agents import AgentConfig, SACAgentConfig, TD3AgentConfig


def create_agent_config(agent_type: str, args: dict) -> AgentConfig:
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
            agent_filename=args.get("agent_filename", "default_sac_agent"),
            policy_lr=args.pop("policy_lr"),
            critic_lr=args.pop("critic_lr"),
            tau=args.pop("tau"),
            gamma=args.pop("gamma"),
        )
    elif agent_type == "TD3":
        return TD3AgentConfig(
            agent_mode="TD3",
            agent_filename=args.get("agent_filename", "default_td3_agent"),
            policy_lr=args.pop("policy_lr"),
            critic_lr=args.pop("critic_lr"),
            tau=args.pop("tau"),
            gamma=args.pop("gamma"),
        )
    else:
        raise ValueError(f"Unsupported agent type: {agent_type}")
