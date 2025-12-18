"""
@fileoverview
Abstract class with clear interface to ensure easy swaps in the training logic.
"""

import logging
import os
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import final
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from hockey.hockey_env import BasicOpponent, HumanOpponent
from utils.custom_parser import OpponentConfig, AgentConfig

import wandb


@dataclass
class AgentCriticConfig(AgentConfig):
    """Configuration dataclass for Actor Critic Agents

    Attributes:
        policy_lr (float): Learning rate for the policy network
        critic_lr (float): Learning rate for the critic networks
        value_lr (float): Learning rate for the value network
        gamma (float): Discount factor for future rewards
        tau (float): Polyak averaging factor for target network updates
        alpha (float): Entropy regularization coefficient
        epsilon (float): Small constant for numerical stability
    """

    policy_lr: float
    critic_lr: float
    value_lr: float
    gamma: float
    tau: float
    epsilon: float = 1e-6


@dataclass
class Checkpoint:
    agent_config: AgentConfig
    networks_state_dict: dict
    optimizers_state_dict: dict


class AbstractAgent(ABC):
    def __init__(self, agent_config: AgentConfig, opponent_config: OpponentConfig, train_env: gym.Env, eval_env: gym.Env) -> None:
        """Abstract Interface to define logging, checkpointing and definition of interfaces which allow for model swaps.

        Args:
            agent_config (AgentConfig): Hyperparameter config for a RL Agent.
            opponent_config (OpponentConfig): The configurations for the opponent.
            train_env (gym.Env): training gym environment.
            eval_env (gym.Env): evaluation gym environment.
        """

        super().__init__()

        self.agent_config = agent_config

        self._train_env = train_env
        self._eval_env = eval_env

        # networks registry to allow for a varying amount of networks
        self.networks = nn.ModuleDict()
        # optimizer registry
        self.optimizers = {}

        # get the available devices
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self._eval_win_ratio = -1.0

        self.dynamically_load_opponent(opponent_config)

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

        if "policy" not in self.networks.keys():
            logging.error(
                "A policy network has to exist for sampling the next actions")
            raise RuntimeError(
                "A policy network has to exist for sampling the next actions")

    @final
    def _register_component(self, name: str, network: nn.Module, lr: float) -> None:
        """Registration method to add networks and optimizers to the registries

        Args:
            name (str): Name of the Model (used as key in the registry)
            network (nn.Module): Neural Network as function approximator
            lr (float): learning rate
            is_target (bool, optional): Flag which indicates if the network is target network. Defaults to False.
        """
        # store model in networks registry with correct device
        self.networks[name] = network.to(self.device)

        if lr:
            # extract trainable parameters from network parameters
            params = [p for p in network.parameters() if p.requires_grad]

            # if we have found trainable parameters then we create an optimizer for those
            if params:
                self.optimizers[name] = torch.optim.AdamW(params=params, lr=lr)
                logging.info(f"Added optimizer for network {name}")
            else:
                logging.warning("No trainable parameters found")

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
                    logging.info(
                        f"Initiliazed target parameters of network {name} to parameters of trained network {model_name}")
                else:
                    logging.error(
                        f"The model setup is incorrect. The model {name} has no registered trained model")
                    raise RuntimeError(
                        f"The model setup is incorrect. The model {name} has no registered trained model")

    @final
    def dynamically_load_opponent(self, op_cfg: OpponentConfig) -> None:
        """Dynamically load an opponent agent based on the provided name.

        Args:
            op_cfg (OpponentConfig): Configuration for the opponent agent.
        """
        logging.info(f"Loading opponent agent: {op_cfg.opponent_name}")
        if op_cfg.opponent_name == "basic":
            self.opponent = BasicOpponent(weak=op_cfg.weak_opponent)
        elif op_cfg.opponent_name == "human":
            self.opponent = HumanOpponent(
                env=self._train_env, player=op_cfg.player)
        else:
            raise ValueError(
                f"Opponent '{op_cfg.opponent_name}' is not recognized.")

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

            avg_eval_reward, avg_eval_win_ratio = self.eval(
                step=step, seeds=seeds)

            if avg_eval_win_ratio > self._eval_win_ratio:
                self._eval_win_ratio = avg_eval_win_ratio
                logging.info(f"Saving checkpoint at step {step}...")
                with tempfile.TemporaryDirectory() as tmpdir:
                    model_name = f"{artifact_name}_step_{step}.pth"
                    out_file = os.path.join(tmpdir, model_name)

                    policy_agent = f"{artifact_name}_policy_agent_step_{step}.pth"

                    out_file_policy = os.path.join(tmpdir, policy_agent)

                    checkpoint = {"step": step, **self._get_checkpoint_data()}

                    torch.save(checkpoint, out_file)
                    torch.save(
                        self.networks["policy"].state_dict(), out_file_policy)

                    checkpoint_artifact = wandb.Artifact(
                        name=artifact_name,
                        type="model",
                        description="Trained RL Agent Model",
                        metadata={
                            "step": step, "val_reward": avg_eval_reward, "win_ratio": avg_eval_win_ratio},
                    )

                    policy_artifact = wandb.Artifact(
                        name=f"{artifact_name}_policy_agent_step_{step}",
                        type="model",
                        description="Trained RL Agent Model",
                        metadata={
                            "step": step, "val_reward": avg_eval_reward, "win_ratio": avg_eval_win_ratio},
                    )

                    checkpoint_artifact.add_file(out_file, name=model_name)

                    policy_artifact.add_file(
                        out_file_policy, name=policy_agent)

                    wandb.log_artifact(checkpoint_artifact,
                                       aliases=["latest", "best"])

                    wandb.log_artifact(policy_artifact, aliases=[
                                       "latest", "best"])

        except Exception as e:
            logging.error(f"Failed to save checkpoint for step {step}: {e}")

        finally:
            self._set_model_to_train()

    def _get_checkpoint_data(self) -> Checkpoint:
        """Create training checkpoint config

        Returns:
            Checkpoint: Checkpoint to save via torch.save.
        """
        return Checkpoint(
            agent_config=self.agent_config,
            networks_state_dict=self.networks.state_dict(),
            optimizers_state_dict={name: optim.state_dict()
                                   for name, optim in self.optimizers.items()},
        )

    def training_step(self, batch: np.ndarray, step: int) -> float:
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
        if batch:
            logging.warning("Received empty batch for training.")
            return 0.0

        states = batch[:, 0]
        actions = batch[:, 1]
        rewards = batch[:, 2]
        next_states = batch[:, 3]
        dones = batch[:, 4]

        states = torch.tensor(
            np.vstack(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(
            np.vstack(actions), dtype=torch.float32, device=self.device)
        rewards = torch.tensor(
            np.vstack(rewards), dtype=torch.float32, device=self.device)
        next_states = torch.tensor(
            np.vstack(next_states), dtype=torch.float32, device=self.device)
        dones = torch.tensor(
            np.vstack(dones), dtype=torch.float32, device=self.device)

        training_metrics = self._train(
            states=states, actions=actions, rewards=rewards, next_states=next_states, dones=dones)

        if "loss" not in training_metrics:
            raise KeyError(
                "Training metrics must include 'loss' key for logging.")

        # log metrics to W&B with train prefix.
        metrics = {f"train/{key}": value for key,
                   value in training_metrics.items()}

        metrics["step"] = step

        print("METRICS:", metrics)

        wandb.log(metrics)
        return training_metrics["loss"].item()

    def load_checkpoint(self, checkpoint: Checkpoint) -> None:
        """Load model and optimizer states from a checkpoint.

        Args:
            checkpoint (Checkpoint): Checkpoint containing model and optimizer states.
        """
        self.agent_config = checkpoint.agent_config
        self.networks.load_state_dict(checkpoint.networks_state_dict)
        for name, optim_state in checkpoint.optimizers_state_dict.items():
            if name in self.optimizers:
                self.optimizers[name].load_state_dict(optim_state)
            else:
                logging.warning(
                    f"Optimizer '{name}' not found in the current agent. Skipping loading its state.")

    def eval(self, step: int, seeds: list[int]) -> tuple[float, float]:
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
                    action = self.select_action(state)
                    # opponent needs to act based on its own observation otherwise both agents will play on the same goal
                    state_opp = self._eval_env.obs_agent_two()
                    op_action = self.opponent.act(state_opp)
                    # swapped the actions here for right player
                    next_state, reward, terminated, truncated, info = self._eval_env.step(
                        np.hstack((action, op_action)))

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
                    f"Evaluation Episode {episode + 1:>8}: Started: {self._eval_env.one_starts} | Wins: {episode_wins.count(1):>7}/{len(episode_wins):>7} | Draws: {episode_wins.count(0):>7}/{len(episode_wins):>7} | Losses: {episode_wins.count(-1):>7}/{len(episode_wins):>7}"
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
                "eval/reward": wandb.Histogram(episode_rewards),
                "eval/avg_reward": avg_reward,
                "eval/median_reward": median_reward,
                "eval/win_ratio": win_ratio,
                "eval/draw_ratio": draw_ratio,
                "eval/losses_ratio": losses_ratio,
                "step": step,
            }
        )

        logging.info(
            "########################################################################")
        logging.info("Performance over Evaluation Episodes:")
        logging.info(f"Average Reward: {avg_reward::>10.2f}")
        logging.info(f"Median Reward: {median_reward::>10.2f}")
        logging.info(f"Win Ratio: {win_ratio:>10.2f}")
        logging.info(f"Draw Ratio: {draw_ratio::>10.2f}")
        logging.info(f"Losses Ratio: {losses_ratio::>10.2f}")

        return avg_reward, win_ratio

    @abstractmethod
    def select_action(self, state: np.ndarray) -> np.ndarray:
        """Select an action based on the current state.

        Args:
            state (np.ndarray): Current environment state.

        Returns:
            np.ndarray: Action chosen by the agent.
        """
        raise NotImplementedError(
            "select_action method must be implemented in subclasses.")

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
        raise NotImplementedError(
            "train method must be implemented in subclasses.")


class AbstractActorCriticAgent(AbstractAgent, ABC):
    """Abstract Interface for RL Methods that implement the Actor Critic Framework"""

    @final
    def select_action(self, state: np.ndarray) -> np.ndarray:
        """Select the next action based on the current state

        Args:
            state (np.ndarray): batch of current states.

        Returns:
            np.ndarray: batch of next actions.
        """
        if self.networks["policy"].training:
            return self._select_action_train(state)
        else:
            return self._select_action_eval(state)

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
                            target_param.data.copy_(
                                self.agent_config.tau * param.data + (1 - self.agent_config.tau) * target_param.data)
                else:
                    logging.error(
                        f"The model setup is incorrect. The model {name} has no registered trained model")
                    raise RuntimeError(
                        f"The model setup is incorrect. The model {name} has no registered trained model")

    @final
    def _compute_bellmann_target(self, rewards: torch.Tensor, dones: torch.Tensor, next_q_values: torch.Tensor) -> torch.Tensor:
        """Compute the bellmann target

        Args:
            rewards (torch.Tensor): batch of rewards
            dones (torch.Tensor): batch of dones
            next_q_values (torch.Tensor): batch of next q values

        Returns:
            torch.Tensor: batch of bellmann targets
        """
        return rewards + self.agent_config.gamma * (1 - dones) * next_q_values

    @final
    def _compute_soft_bellmann_target(self, rewards: torch.Tensor, dones: torch.Tensor, min_q_target: torch.Tensor, log_prob_next_actions: torch.Tensor) -> torch.Tensor:
        """Compute the soft bellmann target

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
    def _compute_policy_loss(self, state: torch.Tensor) -> torch.Tensor:
        """Compute the policy loss.

        Args:
            state (torch.Tensor): Batch of states.

        Returns:
            torch.Tensor: Computed policy loss.
        """
        raise NotImplementedError(
            "_compute_policy_loss method must be implemented in subclasses.")

    @abstractmethod
    def _compute_critic_loss(self, state: torch.Tensor, action: torch.Tensor, reward: torch.Tensor, next_state: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        """Compute the critic loss.

        Args:
            state (torch.Tensor): Batch of states.
            action (torch.Tensor): Batch of actions.
            reward (torch.Tensor): Batch of rewards.
            next_state (torch.Tensor): Batch of next states.
            done (torch.Tensor): Batch of done flags.

        Returns:
            torch.Tensor: Computed critic loss.
        """
        raise NotImplementedError(
            "_compute_critic_loss method must be implemented in subclasses.")

    @abstractmethod
    def _select_action_train(self, state: np.ndarray) -> np.ndarray:
        """Select an action during training based on the current state.

        Args:
            state (np.ndarray): Current environment state.

        Returns:
            np.ndarray: Action chosen by the agent.
        """
        raise NotImplementedError(
            "select_action_train method must be implemented in subclasses.")

    @abstractmethod
    def _select_action_eval(self, state: np.ndarray) -> np.ndarray:
        """Select an action during evaluation based on the current state.

        Args:
            state (np.ndarray): Current environment state.

        Returns:
            np.ndarray: Action chosen by the agent.
        """
        raise NotImplementedError(
            "select_action_eval method must be implemented in subclasses.")

    @abstractmethod
    def _update_policy_network(self, states: torch.Tensor) -> torch.Tensor:
        """Update the policy network.

        Args:
            states (torch.Tensor): Batch of states.

        Returns:
            torch.Tensor: Policy loss.
        """
        raise NotImplementedError(
            "_update_policy_network method must be implemented in subclasses.")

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
        raise NotImplementedError(
            "_update_critic_networks method must be implemented in subclasses.")
