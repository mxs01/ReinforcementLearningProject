from configs.agents import AgentConfig, DistributionalSACAgentConfig, SACAgentConfig, TD3AgentConfig, A_TD3AgentConfig, PPOAgentConfig
from dataclasses import fields
from configs import LeagueTrainingConfig
import logging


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
        # Pop A-TD3-specific args that may have been added by the CLI parser
        (args.pop("adaptive_weights_actor", None),)
        (args.pop("smoothing_coeff_beta_actor", None),)
        (args.pop("actor_weight_xi1", None),)
        (args.pop("actor_weight_xi2", None),)
        (args.pop("adaptive_weights_critic", None),)
        (args.pop("smoothing_coeff_beta_critic", None),)
        (args.pop("critic_weight_eta1", None),)
        (args.pop("critic_weight_eta2", None),)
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
        _caller_keys = {"buffer_size", "replay_buffer"}
        unused_keys = set(args.keys()) - {f.name for f in fields(LeagueTrainingConfig)} - _caller_keys
        for key in unused_keys:
            logging.warning(f"Argument '{key}' is not used in LeagueTrainingConfig and will be ignored.")
            args.pop(key)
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
        # Pop A-TD3-specific args that may have been added by the CLI parser
        (args.pop("adaptive_weights_actor", None),)
        (args.pop("smoothing_coeff_beta_actor", None),)
        (args.pop("actor_weight_xi1", None),)
        (args.pop("actor_weight_xi2", None),)
        (args.pop("adaptive_weights_critic", None),)
        (args.pop("smoothing_coeff_beta_critic", None),)
        (args.pop("critic_weight_eta1", None),)
        (args.pop("critic_weight_eta2", None),)
        config = TD3AgentConfig(
            agent_mode="TD3",
            agent_filename=args.get("agent_filename", "default_td3_agent"),
            policy_lr=args.pop("policy_lr"),
            critic_lr=args.pop("critic_lr"),
            tau=args.pop("tau"),
            gamma=args.pop("gamma"),
            update_frequency=args.pop("update_frequency"),
            exploration_noise=args.pop("exploration_noise"),
            policy_noise=args.pop("policy_noise"),
            noise_clip=args.pop("noise_clip"),
        )
        if hidden_sizes is not None:
            config.hidden_sizes = hidden_sizes
        _caller_keys = {"buffer_size", "replay_buffer"}
        unused_keys = set(args.keys()) - {f.name for f in fields(LeagueTrainingConfig)} - _caller_keys
        for key in unused_keys:
            logging.warning(f"Argument '{key}' is not used in LeagueTrainingConfig and will be ignored.")
            args.pop(key)
        return config
    elif agent_type == "A_TD3":
        # Pop SAC-specific args that may have been added by the CLI parser
        args.pop("alpha", None)
        args.pop("auto_alpha", None)
        args.pop("alpha_init", None)
        args.pop("alpha_lr", None)
        args.pop("target_entropy", None)
        args.pop("log_lower_bound", None)
        args.pop("log_upper_bound", None)
        config = A_TD3AgentConfig(
            agent_mode=agent_type,
            agent_filename=args["agent_filename"],
            policy_lr=args.pop("policy_lr"),
            critic_lr=args.pop("critic_lr"),
            gamma=args.pop("gamma"),
            tau=args.pop("tau"),
            update_frequency=args.pop("update_frequency"),
            exploration_noise=args.pop("exploration_noise"),
            policy_noise=args.pop("policy_noise"),
            noise_clip=args.pop("noise_clip"),
            adaptive_weights_actor=args.pop("adaptive_weights_actor"),
            smoothing_coeff_beta_actor=args.pop("smoothing_coeff_beta_actor"),
            actor_weight_xi1=args.pop("actor_weight_xi1"),
            actor_weight_xi2=args.pop("actor_weight_xi2"),
            adaptive_weights_critic=args.pop("adaptive_weights_critic"),
            smoothing_coeff_beta_critic=args.pop("smoothing_coeff_beta_critic"),
            critic_weight_eta1=args.pop("critic_weight_eta1"),
            critic_weight_eta2=args.pop("critic_weight_eta2"),
        )
        if hidden_sizes is not None:
            config.hidden_sizes = hidden_sizes
        _caller_keys = {"buffer_size", "replay_buffer"}
        unused_keys = set(args.keys()) - {f.name for f in fields(LeagueTrainingConfig)} - _caller_keys
        for key in unused_keys:
            logging.warning(f"Argument '{key}' is not used in LeagueTrainingConfig and will be ignored.")
            args.pop(key)
        return config

    elif agent_type == "DISTRIBUTIONAL_SAC":
        (args.pop("adaptive_weights_actor", None),)
        (args.pop("smoothing_coeff_beta_actor", None),)
        (args.pop("actor_weight_xi1", None),)
        (args.pop("actor_weight_xi2", None),)
        (args.pop("adaptive_weights_critic", None),)
        (args.pop("smoothing_coeff_beta_critic", None),)
        (args.pop("critic_weight_eta1", None),)
        (args.pop("critic_weight_eta2", None),)
        config = DistributionalSACAgentConfig(
            agent_mode="DISTRIBUTIONAL_SAC",
            agent_filename=args.get("agent_filename", "default_distributional_sac_agent"),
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
            risk_distortion=args.pop("risk_distortion", "neutral"),
            risk_param=args.pop("risk_param", 1.0),
            risk_schedule=args.pop("risk_schedule", False),
            risk_schedule_steps=args.pop("risk_schedule_steps", 2_000_000),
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
        # PPO doesn't use these, so we pop it 
        args.pop("critic_lr", None)
        args.pop("lr_warmup_steps", None)
        args.pop("normalize_rewards", None)
        args.pop("tau", None)
        
        config = PPOAgentConfig(
            agent_mode="PPO",
            agent_filename=args.get("agent_filename", "default_ppo_agent"),
            policy_lr=args.pop("policy_lr"),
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

            # --- Pink Noise ---
            use_pink_noise=args.pop("use_pink_noise", False),
            pink_scale=args.pop("pink_scale", 0.0),
            pink_beta=args.pop("pink_beta", 1.0),
            pink_scale_shoot=args.pop("pink_scale_shoot", 0.0),
            pink_reset_on_done=args.pop("pink_reset_on_done", True),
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
        # PPO doesn't use these, so we pop it 
        args.pop("critic_lr", None)
        args.pop("lr_warmup_steps", None)
        args.pop("normalize_rewards", None)
        args.pop("tau", None)
        
        config = PPOAgentConfig(
            agent_mode="PPO",
            agent_filename=args.get("agent_filename", "default_ppo_agent"),
            policy_lr=args.pop("policy_lr"),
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

            # --- Pink Noise ---
            use_pink_noise=args.pop("use_pink_noise", False),
            pink_scale=args.pop("pink_scale", 0.0),
            pink_beta=args.pop("pink_beta", 1.0),
            pink_scale_shoot=args.pop("pink_scale_shoot", 0.0),
            pink_reset_on_done=args.pop("pink_reset_on_done", True),
        )
        if hidden_sizes is not None:
            config.hidden_sizes = hidden_sizes
        return config
    else:
        raise ValueError(f"Unsupported agent type: {agent_type}")
