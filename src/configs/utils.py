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
            alpha=args.pop("alpha", 0.2),
            auto_alpha=args.pop("auto_alpha", True),
            alpha_init=args.pop("alpha_init", 0.2),
            alpha_lr=args.pop("alpha_lr", 3e-4),
            target_entropy=args.pop("target_entropy", None),
            grad_clip_norm=args.pop("grad_clip_norm", 1.0),
            alpha_min=args.pop("alpha_min", 0.01),
            reward_clip=args.pop("reward_clip", 10.0),
        )
    elif agent_type == "TD3":
        # Pop SAC-specific args that may have been added by the CLI parser
        args.pop("alpha", None)
        args.pop("auto_alpha", None)
        args.pop("alpha_init", None)
        args.pop("alpha_lr", None)
        args.pop("target_entropy", None)
        args.pop("grad_clip_norm", None)
        args.pop("alpha_min", None)
        args.pop("reward_clip", None)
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
