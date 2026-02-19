from configs.agents import AgentConfig, SACAgentConfig, TD3AgentConfig, PPOAgentConfig


def create_agent_config(agent_type: str, args: dict) -> AgentConfig:
    """Utility factory method to create agent configs

    Args:
            agent_type (str): Type of agent

    Raises:
            ValueError: If the agent type is unsupported

    Returns:
            AgentConfig: The created agent configuration
    """
    # Parse hidden_sizes from args (may be a list of ints from CLI)
    hidden_sizes = args.pop("hidden_sizes", None)
    lr_warmup_steps = args.pop("lr_warmup_steps", 1000)
    # --no_normalize_rewards flag inverts to normalize_rewards=False
    no_normalize_rewards = args.pop("no_normalize_rewards", False)
    normalize_rewards = not no_normalize_rewards

    if agent_type == "SAC":
        config = SACAgentConfig(
            agent_mode="SAC",
            agent_filename=args.get("agent_filename", "default_sac_agent"),
            policy_lr=args.pop("policy_lr"),
            critic_lr=args.pop("critic_lr"),
            tau=args.pop("tau"),
            gamma=args.pop("gamma"),
            alpha=args.pop("alpha", 0.2),
            auto_alpha=args.pop("auto_alpha", True),
            alpha_init=args.pop("alpha_init", 0.5),
            alpha_lr=args.pop("alpha_lr", 1e-4),
            target_entropy=args.pop("target_entropy", None),
            log_lower_bound=args.pop("log_lower_bound", -5.0),
            log_upper_bound=args.pop("log_upper_bound", 2.0),
            lr_warmup_steps=lr_warmup_steps,
            normalize_rewards=normalize_rewards,
        )
        if hidden_sizes is not None:
            config.hidden_sizes = hidden_sizes
        return config
    elif agent_type == "TD3":
        # Pop SAC-specific args that may have been added by the CLI parser
        args.pop("alpha", None)
        args.pop("auto_alpha", None)
        args.pop("alpha_init", None)
        args.pop("alpha_lr", None)
        args.pop("target_entropy", None)
        args.pop("log_lower_bound", None)
        args.pop("log_upper_bound", None)
        config = TD3AgentConfig(
            agent_mode="TD3",
            agent_filename=args.get("agent_filename", "default_td3_agent"),
            policy_lr=args.pop("policy_lr"),
            critic_lr=args.pop("critic_lr"),
            tau=args.pop("tau"),
            gamma=args.pop("gamma"),
            lr_warmup_steps=lr_warmup_steps,
            normalize_rewards=normalize_rewards,
        )
        if hidden_sizes is not None:
            config.hidden_sizes = hidden_sizes
        return config
    elif agent_type == "PPO":
        args.pop("alpha", None)
        args.pop("auto_alpha", None)
        args.pop("alpha_init", None)
        args.pop("alpha_lr", None)
        args.pop("target_entropy", None)
        # PPO doesn't use these, so we pop it to avoid errors for testing
        args.pop("critic_lr", None)
        args.pop("lr_warmup_steps", None)
        args.pop("normalize_rewards", None)
        args.pop("tau", None)



        config = PPOAgentConfig(
            agent_mode="PPO",
            agent_filename=args.get("agent_filename", "default_ppo_agent"),
            policy_lr=args.pop("policy_lr"),
            #critic_lr=args.pop("critic_lr"),
            gamma=args.pop("gamma"),
            gae_lambda=args.pop("gae_lambda", 0.95),
            clip_eps=args.pop("clip_eps", 0.2),
            ent_coef=args.pop("ent_coef", 0.0),
            vf_coef=args.pop("vf_coef", 0.5),
            ppo_epochs=args.pop("ppo_epochs", 10),
            minibatch_size=args.pop("minibatch_size", 64),
            max_grad_norm=args.pop("max_grad_norm", 0.5),
            log_lower_bound=args.pop("log_lower_bound", -5.0),
            log_upper_bound=args.pop("log_upper_bound", 2.0),
            epsilon=args.pop("epsilon", 1e-6),
            use_tanh_squash=args.pop("use_tanh_squash", True),
            target_kl=args.pop("target_kl", None),
            #lr_warmup_steps=lr_warmup_steps,
            #normalize_rewards=normalize_rewards,
        )
        if hidden_sizes is not None:
            config.hidden_sizes = hidden_sizes
        return config

    else:
        raise ValueError(f"Unsupported agent type: {agent_type}")
