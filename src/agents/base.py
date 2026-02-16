"""
@fileoverview
Abstract class with clear interface to ensure easy swaps in the training logic.
"""

import logging
import os
import tempfile
from abc import ABC, abstractmethod
from typing import Optional, Union, final, Literal
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from dataclasses import asdict
from configs import Checkpoint, AgentConfig
from utils.obs_normalizer import RunningMeanStd
import wandb


class AbstractAgent(ABC):
    def __init__(self, agent_config: AgentConfig, state_dim: tuple, action_dim: tuple, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Abstract Interface to define logging, checkpointing and definition of interfaces which allow for model swaps.

        Args:
            agent_config (AgentConfig): Hyperparameter config for a RL Agent.
            state_dim (tuple): state dimension.
            action_dim (tuple): action dimension.
            train_env (gym.Env): training gym environment.
            eval_env (gym.Env): evaluation gym environment.
        """

        super().__init__()

        self.agent_config = agent_config

        self._train_env = train_env
        self._eval_env = eval_env
        self.action_dim = action_dim
        self.state_dim = state_dim

        # networks registry to allow for a varying amount of networks
        self.networks = nn.ModuleDict()
        # optimizer registry
        self.optimizers = {}
        # learning rate scheduler registry
        self._lr_schedulers = {}

        # get the available devices
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._eval_win_ratio = -1.0

        # Online observation normalizer (Welford running mean/std).
        # Normalizes observations to ~zero mean, unit variance before feeding
        # into networks. Updated with each new observation in train mode.
        # Raw observations are stored in the replay buffer; normalization
        # happens at read-time so statistics can drift safely.
        self.obs_normalizer = RunningMeanStd(shape=state_dim)

    @final
    def _sanity_check_networks(self) -> None:
        """Sanity Check to verify if the setup of the network is sound. A registry is sound if

            1. At least one network exists
            2. Policy network exists
            3. At least one optimizer exists


        Raises:
            RuntimeError: No networks are registered.
            RuntimeError: No optimizers are registered.
            RuntimeError: A policy network has to exist for sampling the next actions.
        """
        if len(self.networks.keys()) == 0:
            logging.error("No networks are registered")
            raise RuntimeError("No networks are registered")

        if len(self.optimizers.keys()) == 0:
            logging.error("No optimizers are registered")
            raise RuntimeError("No optimizers are registered")

        if "policy" not in self.optimizers:
            logging.error("A policy optimizer has to exist for updating the policy network")
            raise RuntimeError("A policy optimizer has to exist for updating the policy network")

        if "policy" not in self.networks.keys():
            logging.error("A policy network has to exist for sampling the next actions")
            raise RuntimeError("A policy network has to exist for sampling the next actions")

    @final
    def _register_component(self, name: str, network: type[nn.Module], action_dim: tuple, state_dim: tuple, lr: Optional[float] = None, **kwargs) -> None:
        """Registration method to add networks and optimizers to the registries

        Args:
            name (str): Name of the Model (used as key in the registry)
            network (type[nn.Module]): Class of the Neural Network as function approximator
            action_dim (tuple): action dimension
            state_dim (tuple): state dimension
            lr (Optional[float], optional): learning rate. Defaults to None.
            **kwargs: Additional keyword arguments passed to the network constructor.
        """
        # store model in networks registry with correct device
        model = network(state_dim=state_dim, action_dim=action_dim, **kwargs).to(self.device)
        self.networks[name] = model

        if lr is not None:
            # extract trainable parameters from network parameters
            params = [p for p in model.parameters() if p.requires_grad]

            # if we have found trainable parameters then we create an optimizer for those
            if params:
                self.optimizers[name] = torch.optim.Adam(params=params, lr=lr)
                logging.info(f"Added optimizer for network {name}")
            else:
                logging.warning("No trainable parameters found")

    @final
    def _init_lr_schedulers(self) -> None:
        """Initialize linear warmup LR schedulers for all registered optimizers.

        Call this after all components are registered (i.e. at end of subclass __init__).
        Warmup linearly ramps LR from 0 to the base LR over ``lr_warmup_steps`` training steps.
        """
        warmup_steps = getattr(self.agent_config, "lr_warmup_steps", 0)
        if warmup_steps <= 0:
            return

        for name, optimizer in self.optimizers.items():
            def lr_lambda(step: int, warmup=warmup_steps) -> float:
                return min(1.0, (step + 1) / warmup)

            self._lr_schedulers[name] = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            logging.info(f"Added linear warmup scheduler ({warmup_steps} steps) for optimizer '{name}'")

    @final
    def _step_lr_schedulers(self) -> None:
        """Step all registered LR schedulers (call once per training step)."""
        for scheduler in self._lr_schedulers.values():
            scheduler.step()

    @final
    def _initialize_target_networks(self) -> None:
        """Initialize the target and the q networks with the same weight matrix"""
        for name in self.networks.keys():
            if name.startswith("target_"):
                # remove the target_prefix
                model_name = name.replace("target_", "")

                if model_name in self.networks:
                    trained_model = self.networks[model_name]
                    target_network = self.networks[name]

                    target_network.load_state_dict(trained_model.state_dict())
                    logging.info(f"Initiliazed target parameters of network {name} to parameters of trained network {model_name}")
                else:
                    logging.error(f"The model setup is incorrect. The model {name} has no registered trained model")
                    raise RuntimeError(f"The model setup is incorrect. The model {name} has no registered trained model")

    @final
    def _set_model_to_train(self) -> None:
        """Set all non-target network to training."""
        for name, network in self.networks.items():
            if not name.startswith("target_"):
                network.train()

    @final
    def _set_model_to_eval(self) -> None:
        """Set all networks to evaluation mode."""
        for network in self.networks.values():
            network.eval()

    @final
    def save_checkpoint(self, artifact_name: str, step: int, seeds: list[int]) -> None:
        """Save model and optimizer states as a W&B artifact.

        Args:
            artifact_name (str): Name of the model artifact.
            step (int): Training step number associated with checkpoint.
            seeds (list[int]): list of seeds for evaluation episodes
        """
        try:
            logging.info(f"Evaluating model for checkpoint at step {step}...")

            aliases = [f"step_{step}", "latest"]

            avg_eval_reward, avg_eval_win_ratio = self.eval(step=step, seeds=seeds)

            is_best_model = avg_eval_win_ratio > self._eval_win_ratio

            if is_best_model:
                self._eval_win_ratio = avg_eval_win_ratio
                aliases.append("best")
            logging.info(f"Saving checkpoint at step {step}...")
            with tempfile.TemporaryDirectory() as tmpdir:
                model_name = f"{artifact_name}.pth"
                unique_artifact_name = f"{artifact_name}-{wandb.run.id}.pth"

                out_file = os.path.join(tmpdir, model_name)

                checkpoint = {"step": step, **asdict(self._get_checkpoint_data())}

                torch.save(checkpoint, out_file)

                checkpoint_artifact = wandb.Artifact(
                    name=unique_artifact_name,
                    type="model",
                    description="Trained RL Agent Model",
                    metadata={"step": step, "val_reward": avg_eval_reward, "win_ratio": avg_eval_win_ratio},
                )

                checkpoint_artifact.add_file(out_file, name=model_name)

                wandb.log_artifact(checkpoint_artifact, aliases=aliases)

        except Exception as e:
            logging.error(f"Failed to save checkpoint for step {step}: {e}")
            raise RuntimeError(f"Failed to save checkpoint for step {step}: {e}")

        finally:
            self._set_model_to_train()

    @final
    def save_checkpoint_without_eval(
        self,
        artifact_name: str,
        step: int,
        avg_eval_reward: float = 0.0,
        avg_eval_win_ratio: float = 0.0,
    ) -> None:
        """Save model and optimizer states as a W&B artifact without internal evaluation.

        Use this when evaluation is handled externally (e.g., via LeagueEvaluator).

        Args:
            artifact_name (str): Name of the model artifact.
            step (int): Training step number associated with checkpoint.
            avg_eval_reward (float): Pre-computed average evaluation reward.
            avg_eval_win_ratio (float): Pre-computed average win ratio.
        """
        try:
            aliases = [f"step_{step}", "latest"]

            is_best_model = avg_eval_win_ratio > self._eval_win_ratio

            if is_best_model:
                self._eval_win_ratio = avg_eval_win_ratio
                aliases.append("best")

            logging.info(f"Saving checkpoint at step {step}...")
            with tempfile.TemporaryDirectory() as tmpdir:
                model_name = f"{artifact_name}.pth"
                unique_artifact_name = f"{artifact_name}-{wandb.run.id}.pth"

                out_file = os.path.join(tmpdir, model_name)

                checkpoint = {"step": step, **asdict(self._get_checkpoint_data())}

                torch.save(checkpoint, out_file)

                checkpoint_artifact = wandb.Artifact(
                    name=unique_artifact_name,
                    type="model",
                    description="Trained RL Agent Model",
                    metadata={"step": step, "val_reward": avg_eval_reward, "win_ratio": avg_eval_win_ratio},
                )

                checkpoint_artifact.add_file(out_file, name=model_name)

                wandb.log_artifact(checkpoint_artifact, aliases=aliases)

        except Exception as e:
            logging.error(f"Failed to save checkpoint for step {step}: {e}")
            raise RuntimeError(f"Failed to save checkpoint for step {step}: {e}")

    def _get_checkpoint_data(self) -> Checkpoint:
        """Create training checkpoint config

        Returns:
            Checkpoint: Checkpoint to save via torch.save.
        """
        return Checkpoint(
            agent_config=self.agent_config,
            action_dim=self.action_dim,
            state_dim=self.state_dim,
            networks_state_dict=self.networks.state_dict(),
            optimizers_state_dict={name: optim.state_dict() for name, optim in self.optimizers.items()},
            obs_normalizer_state=self.obs_normalizer.state_dict(),
        )

    @final
    def copy_weights_from(self, other: "AbstractAgent") -> None:
        """Copy network weights from another agent.

        This is used in league training to reset exploiters to the main agent's weights.

        Args:
            other (AbstractAgent): The agent to copy weights from.
        """
        self.networks.load_state_dict(other.networks.state_dict())
        # Also copy observation normalizer state so the exploiter starts
        # with the same normalization statistics as the main agent.
        self.obs_normalizer.load_state_dict(other.obs_normalizer.state_dict())
        logging.info("Copied network weights and obs normalizer from agent to current agent")

    def training_step(self, batch: np.ndarray, step: int, weights: torch.Tensor = None, log_prefix: str = "train") -> tuple[float, np.ndarray]:
        """Wrapper to ensure consistent W&B logging

        Args:
            batch (np.ndarray): Sampled batch of experiences.
            step (int): current step in training loop

        Returns:
            float: loss value
        """

        # check if the network is setup properly
        self._sanity_check_networks()

        self._set_model_to_train()

        # simple guard to check for empty batches
        if batch is None or len(batch) == 0:
            logging.warning("Received empty batch for training.")
            return 0.0

        if weights is not None:
            weights = weights.to(self.device)

        states = batch[0]
        actions = batch[1]
        rewards = batch[2]
        next_states = batch[3]
        dones = batch[4]
        states = torch.tensor(np.vstack(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(np.vstack(actions), dtype=torch.float32, device=self.device)
        rewards = torch.tensor(np.vstack(rewards), dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.vstack(next_states), dtype=torch.float32, device=self.device)
        dones = torch.tensor(np.vstack(dones), dtype=torch.float32, device=self.device)

        # Normalize observations using running statistics if enabled.
        # When disabled (default), LayerNorm in the networks handles input
        # normalization without the non-stationarity that comes from drifting
        # normalizer statistics applied to off-policy replay data.
        normalize_obs = getattr(self.agent_config, "normalize_observations", False)
        if normalize_obs:
            states_np = states.cpu().numpy()
            next_states_np = next_states.cpu().numpy()
            states = torch.tensor(self.obs_normalizer.normalize(states_np), dtype=torch.float32, device=self.device)
            next_states = torch.tensor(self.obs_normalizer.normalize(next_states_np), dtype=torch.float32, device=self.device)

        # Scale rewards by a fixed constant to keep Q-values in a reasonable range.
        # This replaces the broken RunningRewardNormalizer which poisoned off-policy
        # replay by producing different normalized values for the same transition
        # each time it was sampled (non-stationary targets).
        normalize_rewards = getattr(self.agent_config, "normalize_rewards", True)
        if normalize_rewards:
            reward_scale = getattr(self.agent_config, "reward_scale", 10.0)
            rewards = rewards / reward_scale

        training_metrics, td_errors = self._train(states=states, actions=actions, rewards=rewards, next_states=next_states, dones=dones, weights=weights)

        # Step learning rate warmup schedulers
        self._step_lr_schedulers()

        if "loss" not in training_metrics:
            raise KeyError("Training metrics must include 'loss' key for logging.")

        # log metrics to W&B with agent-specific prefix.
        metrics = {f"{log_prefix}/{key}": value for key, value in training_metrics.items()}

        logging.info(f"\n \nTraining Metrics at step {step}:")
        for key, value in metrics.items():
            logging.info(f"{key:<20}: {value:>8.2f}")

        wandb.log(metrics, step=step)
        return training_metrics["loss"], td_errors

    def load_checkpoint(self, checkpoint: Checkpoint) -> None:
        """Load model and optimizer states from a checkpoint.

        Args:
            checkpoint (Checkpoint): Checkpoint containing model and optimizer states.
        """
        self.networks.load_state_dict(checkpoint.networks_state_dict)
        self.networks.to(self.device)
        for name, optim_state in checkpoint.optimizers_state_dict.items():
            if name in self.optimizers:
                self.optimizers[name].load_state_dict(optim_state)
            else:
                logging.warning(f"Optimizer '{name}' not found in the current agent. Skipping loading its state.")
        # Restore observation normalizer state if available
        obs_norm_state = getattr(checkpoint, "obs_normalizer_state", None)
        if obs_norm_state is not None:
            self.obs_normalizer.load_state_dict(obs_norm_state)
            logging.info(f"Restored obs normalizer state (count={self.obs_normalizer.count})")
        else:
            logging.info("No obs normalizer state in checkpoint, starting fresh")

    def eval(self, step: int, seeds: list[int], prefix: Literal["eval", "test"] = "eval") -> tuple[float, float]:
        """Evaluate the model for step k.

        Args:
            step (int): current step in training loop
            seeds (list[int]): list of seeds for evaluation episodes

        Returns:
            tuple[float, float]: avg reward, win_ratio
        """
        # check if the network is setup properly
        self._sanity_check_networks()

        episode_rewards = []
        episode_wins = []

        self._set_model_to_eval()

        with torch.no_grad():
            for episode, seed in enumerate(seeds):
                total_episode_reward = 0.0
                state, _ = self._eval_env.reset(seed=seed)

                while True:
                    # rendering
                    self._eval_env.render()

                    action = self.select_action(state)
                    # swapped the actions here for right player
                    next_state, reward, terminated, truncated, info = self._eval_env.step(action)

                    done = terminated or truncated

                    state = next_state

                    # add the reward to the current episode reward
                    total_episode_reward += reward
                    if done:
                        # check for win
                        # Winner logic
                        # -1 = loss, 0 = draw, 1 = win
                        winner = info.get("winner", -1)

                        episode_rewards.append(total_episode_reward)
                        episode_wins.append(winner)
                        break

                logging.info(
                    f"Evaluation Episode {episode + 1:>3}: Started: {getattr(self._eval_env.unwrapped, 'one_starts', 'n/a'):>5} | Wins: {episode_wins.count(1):>4}/{len(episode_wins):>4} | Draws: {episode_wins.count(0):>4}/{len(episode_wins):>4} | Losses: {episode_wins.count(-1):>4}/{len(episode_wins):>4} | Reward: {total_episode_reward:>8.2f}"
                )
        episode_rewards = np.array(episode_rewards, np.float32)
        episode_wins = np.array(episode_wins, np.int8)

        avg_reward = np.mean(episode_rewards)
        median_reward = np.median(episode_rewards)
        win_ratio = np.sum(episode_wins == 1.0) / len(episode_wins)
        losses_ratio = np.sum(episode_wins == -1.0) / len(episode_wins)
        draw_ratio = np.sum(episode_wins == 0.0) / len(episode_wins)

        wandb.log(
            {
                f"{prefix}/reward": wandb.Histogram(episode_rewards),
                f"{prefix}/avg_reward": avg_reward,
                f"{prefix}/median_reward": median_reward,
                f"{prefix}/win_ratio": win_ratio,
                f"{prefix}/draw_ratio": draw_ratio,
                f"{prefix}/losses_ratio": losses_ratio,
            },
            step=step,
        )

        logging.info("########################################################################")
        logging.info("Performance over Evaluation Episodes:")
        logging.info(f"{'Average Reward':<20}: {avg_reward:>8.2f}")
        logging.info(f"{'Median Reward':<20}: {median_reward:>8.2f}")
        logging.info(f"{'Win Ratio':<20}: {win_ratio:>8.2f}")
        logging.info(f"{'Draw Ratio':<20}: {draw_ratio:>8.2f}")
        logging.info(f"{'Losses Ratio':<20}: {losses_ratio:>8.2f}")

        return avg_reward, win_ratio

    @abstractmethod
    def select_action(self, state: np.ndarray) -> np.ndarray:
        """Select an action based on the current state.

        Args:
            state (np.ndarray): Current environment state.

        Returns:
            np.ndarray: Action chosen by the agent.
        """
        raise NotImplementedError("select_action method must be implemented in subclasses.")

    @abstractmethod
    def _train(self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor) -> dict:
        """Train the agent using experiences from the replay buffer.

        Args:
            states (torch.Tensor): Batch of states.
            actions (torch.Tensor): Batch of actions.
            rewards (torch.Tensor): Batch of rewards.
            next_states (torch.Tensor): Batch of next states.
            dones (torch.Tensor): Batch of done flags.
        Returns:
            dict: training metrics to log to W&B.
        """
        raise NotImplementedError("train method must be implemented in subclasses.")


class AbstractActorCriticAgent(AbstractAgent, ABC):
    """Abstract Interface for RL Methods that implement the Actor Critic Framework"""

    @final
    def select_action(self, state: np.ndarray) -> Union[tuple[np.ndarray, np.ndarray], np.ndarray]:
        """Select the next action based on the current state

        Args:
            state (np.ndarray): batch of current states.

        Returns:
            np.ndarray: batch of next actions.
        """
        if self.networks["policy"].training:
            normalize_obs = getattr(self.agent_config, "normalize_observations", False)
            if normalize_obs:
                # Update running observation statistics with this fresh observation
                self.obs_normalizer.update(state)
                # Normalize observation before feeding to policy
                state = self.obs_normalizer.normalize(state)
            actions, log_probs = self._select_action_train(state)
            # Ensure tensors are on CPU before converting to numpy to avoid CUDA conversion errors
            # in case for deterministic actor critic agent
            log_probs_numpy = log_probs.detach().cpu().numpy() if log_probs is not None else None
            return actions.detach().cpu().numpy(), log_probs_numpy
        else:
            normalize_obs = getattr(self.agent_config, "normalize_observations", False)
            if normalize_obs:
                # Normalize observation (but don't update stats in eval mode)
                state = self.obs_normalizer.normalize(state)
            actions = self._select_action_eval(state)
            return actions.detach().cpu().numpy()

    @final
    def _update_target_networks(self) -> None:
        """Update the parameters of the target network"""
        for name in self.networks.keys():
            if name.startswith("target_"):
                # remove the target_prefix
                model_name = name.replace("target_", "")

                if model_name in self.networks:
                    trained_model = self.networks[model_name]
                    target_network = self.networks[name]
                    with torch.no_grad():
                        # update the target networks with polyak averaging
                        for target_param, param in zip(target_network.parameters(), trained_model.parameters()):
                            target_param.data.copy_(self.agent_config.tau * param.data + (1 - self.agent_config.tau) * target_param.data)
                else:
                    logging.error(f"The model setup is incorrect. The model {name} has no registered trained model")
                    raise RuntimeError(f"The model setup is incorrect. The model {name} has no registered trained model")

    @final
    def _compute_bellmann_target(self, rewards: torch.Tensor, dones: torch.Tensor, next_q_values: torch.Tensor) -> torch.Tensor:
        """Compute the bellmann target with Q-value clamping to prevent divergence.

        Args:
            rewards (torch.Tensor): batch of rewards
            dones (torch.Tensor): batch of dones
            next_q_values (torch.Tensor): batch of next q values

        Returns:
            torch.Tensor: batch of bellmann targets
        """
        q_clip = getattr(self.agent_config, "q_value_clip", 200.0)
        target = rewards + self.agent_config.gamma * (1 - dones) * next_q_values
        return torch.clamp(target, -q_clip, q_clip)

    def _compute_soft_bellmann_target(self, rewards: torch.Tensor, dones: torch.Tensor, min_q_target: torch.Tensor, log_prob_next_actions: torch.Tensor) -> torch.Tensor:
        """Compute the soft bellmann target.

        Subclasses (e.g. SAC) may override this to use a learned alpha instead
        of the fixed ``agent_config.alpha``.

        Args:
            rewards (torch.Tensor): batch of rewards
            dones (torch.Tensor): batch of dones
            min_q_target (torch.Tensor): batch of min target q values from target networks 1 and 2
            log_prob_next_actions (torch.Tensor): batch of log probabilities of next actions

        Returns:
            torch.Tensor: soft bellmann target
        """
        v_tilde = min_q_target - self.agent_config.alpha * log_prob_next_actions

        return self._compute_bellmann_target(rewards=rewards, dones=dones, next_q_values=v_tilde)

    @abstractmethod
    def _select_action_train(self, state: np.ndarray) -> np.ndarray:
        """Select an action during training based on the current state.

        Args:
            state (np.ndarray): Current environment state.

        Returns:
            np.ndarray: Action chosen by the agent.
        """
        raise NotImplementedError("select_action_train method must be implemented in subclasses.")

    @abstractmethod
    def _select_action_eval(self, state: np.ndarray) -> np.ndarray:
        """Select an action during evaluation based on the current state.

        Args:
            state (np.ndarray): Current environment state.

        Returns:
            np.ndarray: Action chosen by the agent.
        """
        raise NotImplementedError("select_action_eval method must be implemented in subclasses.")

    @abstractmethod
    def _update_policy_network(self, states: torch.Tensor) -> torch.Tensor:
        """Update the policy network.

        Args:
            states (torch.Tensor): Batch of states.

        Returns:
            torch.Tensor: Policy loss.
        """
        raise NotImplementedError("_update_policy_network method must be implemented in subclasses.")

    @abstractmethod
    def _update_critic_networks(self, states: torch.Tensor, actions: torch.Tensor, soft_bellmann_target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the critic networks.

        Args:
            states (torch.Tensor): Batch of states.
            actions (torch.Tensor): Batch of actions.
            soft_bellmann_target (torch.Tensor): Batch of soft bellmann targets.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: losses of the two critic networks
        """
        raise NotImplementedError("_update_critic_networks method must be implemented in subclasses.")