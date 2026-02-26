"""
@author: Dominique Mayer
@fileoverview: PPO Agent (on-policy actor-critic) with optional colored-noise exploration.

Algorithm references:
- PPO: Schulman et al., "Proximal Policy Optimization Algorithms", 2017.
- GAE: Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation", 2016.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb

from agents.base import AbstractActorCriticAgent
from configs import PPOAgentConfig
from utils.ppo_noise import NoiseConfig, NoiseType, PPOExplorationNoise
from agents.registry import register_rl_agent

class ActorCriticNetwork(nn.Module):
    """Shared-backbone actor-critic network used by PPO.

    The actor outputs the Gaussian mean and a state-independent log_std parameter.
    The critic outputs a scalar V(s).
    """

    def __init__(self, state_dim: tuple, action_dim: tuple) -> None:
        super().__init__()

        obs_dim = int(state_dim[0])
        act_dim = int(action_dim[0])

        # shared feature extractor
        self.mlp = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        # heads
        self.mu_head = nn.Linear(128, act_dim)
        self.value_head = nn.Linear(128, 1)

        # state-independent log std (broadcasted to batch shape)
        self.log_std = nn.Parameter(torch.ones(act_dim) * -1.0)

        # init: small policy head, slightly larger value head
        nn.init.orthogonal_(self.mu_head.weight, gain=0.01)
        nn.init.zeros_(self.mu_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=0.1)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.mlp(states)
        mu = self.mu_head(x)

        # log_std is broadcasted across batch
        log_std = self.log_std.unsqueeze(0).expand_as(mu)

        value = self.value_head(x)
        return mu, log_std, value


def _tanh_log_det_jacobian(z: torch.Tensor) -> torch.Tensor:
    """Compute log|det(d tanh(z) / dz)| summed over action dimensions.

    Used for change-of-variables correction in tanh-squashed Gaussian policies.
    """
    log2 = np.log(2.0)
    return (2.0 * (log2 - z - F.softplus(-2.0 * z))).sum(dim=-1)


def _tanh_squash_action_and_logprob(
    dist: torch.distributions.Normal, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply tanh squashing to latent action z and compute corrected log-prob."""
    action = torch.tanh(z)
    logp = dist.log_prob(z).sum(dim=-1) - _tanh_log_det_jacobian(z)
    return action, logp


@register_rl_agent("PPO")
class PPOAgent(AbstractActorCriticAgent):
    def __init__(
        self,
        agent_config: PPOAgentConfig,
        state_dim: tuple,
        action_dim: tuple,
        train_env: gym.Env,
        eval_env: gym.Env,
    ) -> None:
        super().__init__(agent_config=agent_config, state_dim=state_dim, action_dim=action_dim, train_env=train_env, eval_env=eval_env)
        """Constructor for a PPO Agent (on-policy actor-critic) with optional exploration noise.

        Args:
            agent_config (PPOAgentConfig): configuration of the PPO agent
            state_dim (tuple): dimension of the state space
            action_dim (tuple): dimension of the action space
            train_env (gym.Env): the training gymnasium environment
            eval_env (gym.Env): the evaluation gymnasium environment
        """

        # register policy/value network (shared backbone, separate heads)
        self._register_component("policy", ActorCriticNetwork, action_dim=action_dim, state_dim=state_dim, lr=float(agent_config.policy_lr))

        # PPO hyperparameters
        self.gamma = float(agent_config.gamma)
        self.gae_lambda = float(agent_config.gae_lambda)

        self.clip_eps = float(agent_config.clip_eps)
        self.ent_coef = float(agent_config.ent_coef)
        self.vf_coef = float(agent_config.vf_coef)

        self.ppo_epochs = int(agent_config.ppo_epochs)
        self.minibatch_size = int(agent_config.minibatch_size)
        self.max_grad_norm = float(agent_config.max_grad_norm)

        # log std clamping (needed for numeric stability)
        self.log_lower_bound = float(agent_config.log_lower_bound)
        self.log_upper_bound = float(agent_config.log_upper_bound)

        # assumes a tanh-squashed Gaussian policy for bounded action spaces
        self.use_tanh_squash = bool(agent_config.use_tanh_squash)
        if not self.use_tanh_squash:
            raise ValueError("expects use_tanh_squash=True for bounded action spaces.")

        # optional early stopping via KL threshold (can be None)
        self.target_kl = agent_config.target_kl

        # optional advantage clamp (mostly a safety knob)
        self.adv_clip: Optional[float] = getattr(agent_config, "adv_clip", None)

        # value loss options
        self.clip_value_loss = bool(getattr(agent_config, "clip_value_loss", True))
        self.value_clip_eps = float(getattr(agent_config, "value_clip_eps", self.clip_eps))

        # exploration noise (shifts the mean during rollout collection only)
        self._noise: Optional[PPOExplorationNoise] = None
        self.last_noise: Optional[np.ndarray] = None
        self.last_z: Optional[np.ndarray] = None

        noise_type = str(agent_config.noise_type).lower()
        noise_scale = float(agent_config.noise_scale)
        noise_reset_on_done = bool(agent_config.noise_reset_on_done)

        if noise_type != "none" and noise_scale > 0.0:
            seed = getattr(agent_config, "seed", None)
            self._noise = PPOExplorationNoise(
                NoiseConfig(
                    action_dim=int(self.action_dim[0]),
                    noise_type=NoiseType(noise_type),
                    scale=noise_scale,
                    beta=float(agent_config.noise_beta),
                    theta=float(agent_config.noise_theta),
                    sigma=float(agent_config.noise_sigma),
                    seed=seed,
                    reset_on_done=noise_reset_on_done,
                )
            )

        # action scaling (map tanh output in [-1, 1] to env action space)
        self._init_action_scaling(train_env=train_env, act_dim=int(action_dim[0]))

    def _init_action_scaling(self, train_env: gym.Env, act_dim: int) -> None:
        """Initialize scaling from tanh output [-1, 1] to env action space.

        Args:
            train_env (gym.Env): used to read action_space bounds for scaling
            act_dim (int): action dimension used by the policy
        """
        if hasattr(train_env, "action_space") and hasattr(train_env.action_space, "low"):
            low = np.asarray(train_env.action_space.low, dtype=np.float32).reshape(-1)
            high = np.asarray(train_env.action_space.high, dtype=np.float32).reshape(-1)

            if low.shape[0] < act_dim or high.shape[0] < act_dim:
                raise ValueError(f"Env action_space has dim {low.shape[0]} but agent act_dim={act_dim}")

            self._act_low = torch.tensor(low[:act_dim], device=self.device, dtype=torch.float32)
            self._act_high = torch.tensor(high[:act_dim], device=self.device, dtype=torch.float32)
        else:
            # fallback: assume normalized action range
            self._act_low = torch.full((act_dim,), -1.0, device=self.device, dtype=torch.float32)
            self._act_high = torch.full((act_dim,), 1.0, device=self.device, dtype=torch.float32)

        # action = tanh(z) * scale + bias
        self._scale = (self._act_high - self._act_low) / 2.0
        self._bias = (self._act_high + self._act_low) / 2.0

        # only apply rescale if env range is not[-1, 1]
        self._needs_rescale = bool(
            torch.any(torch.abs(self._scale - 1.0) > 1e-6) or torch.any(torch.abs(self._bias) > 1e-6)
        )


    def _dist_and_value(
        self, states: torch.Tensor
    ) -> tuple[torch.distributions.Normal, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the action distribution and compute the value estimate.

        Args:
            states (torch.Tensor): batch of states

        Returns:
            tuple: (dist, value, mu, log_std)
        """
        mu, log_std, value = self.networks["policy"](states)

        # clamp log_std for numerical stability
        log_std = torch.clamp(log_std, min=self.log_lower_bound, max=self.log_upper_bound)
        std = log_std.exp()

        dist = torch.distributions.Normal(mu, std)
        return dist, value, mu, log_std

    def reset_exploration(self) -> None:
        """Reset the internal exploration noise process (if enabled)."""
        if self._noise is not None:
            self._noise.reset()

    @torch.no_grad()
    def get_value(self, state: np.ndarray) -> float:
        """Return V(s) for a single state (helper for bootstrapping).

        Args:
            state (np.ndarray): single environment state

        Returns:
            float: value estimate
        """
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if state_t.dim() == 1:
            state_t = state_t.unsqueeze(0)

        _, value, _, _ = self._dist_and_value(state_t)
        return float(value.squeeze().item())

    def evaluate_actions(
        self,
        states: torch.Tensor,
        _actions: torch.Tensor,
        noises: Optional[torch.Tensor] = None,
        zs: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate log-probs, entropy and values for PPO updates.

        Note:
            `_actions` is kept in the signature for API consistency. For tanh-squashed policies
            we compute log-probabilities via the stored pre-squash latents `zs`.

        Args:
            states (torch.Tensor): batch of states
            _actions (torch.Tensor): batch of actions (unused)
            noises (Optional[torch.Tensor]): exploration noise eps_t (shift applied to mean)
            zs (Optional[torch.Tensor]): pre-squash latents z_t used for log-prob computation

        Returns:
            tuple: (logp, entropy, value, dbg)
        """
        dist, value, mu, log_std = self._dist_and_value(states)

        if zs is None:
            raise ValueError("evaluate_actions(): zs is required when use_tanh_squash=True")

        # rebuild the behavior distribution if exploration noise was used during rollout collection
        if noises is not None:
            if noises.dim() == 1:
                noises = noises.unsqueeze(0)
            std = log_std.exp()
            dist = torch.distributions.Normal(mu + noises, std)

        logp = dist.log_prob(zs).sum(dim=-1) - _tanh_log_det_jacobian(zs)

        # if the env action space is not [-1, 1], correct the log-prob for scaling
        if self._needs_rescale:
            log_scale = torch.log(self._scale.clamp_min(1e-8)).sum()
            logp = logp - log_scale

        entropy = dist.entropy().sum(dim=-1)
        value = value.squeeze(-1)

        dbg: dict[str, torch.Tensor] = {}  # used for debugging
        return logp, entropy, value, dbg

    def _select_action_train(self, state: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample an action during training (rollout collection).

        Args:
            state (np.ndarray): current environment state

        Returns:
            tuple[torch.Tensor, torch.Tensor]: (action, log_prob) under the behavior policy
        """
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if state_t.dim() == 1:
            state_t = state_t.unsqueeze(0)

        dist, _value, mu, log_std = self._dist_and_value(state_t)
        std = log_std.exp()

        # shift the mean by a noise process 
        eps_z_np: Optional[np.ndarray] = None
        if self._noise is not None:
            eps_z_np = self._noise.sample()
            eps_z = torch.as_tensor(eps_z_np, device=self.device, dtype=torch.float32).unsqueeze(0)
            dist = torch.distributions.Normal(mu + eps_z, std)

        # rollout buffer bookkeeping
        self.last_noise = eps_z_np

        # sample latent action and store z for likelihood consistency
        z = dist.sample()
        self.last_z = z.squeeze(0).detach().cpu().numpy()

        action, log_prob = _tanh_squash_action_and_logprob(dist, z)

        action = action.squeeze(0)
        log_prob = log_prob.squeeze(0)

        # rescale to env action range (and correct log-prob accordingly)
        if self._needs_rescale:
            action = action * self._scale + self._bias
            log_prob = log_prob - torch.log(self._scale.clamp_min(1e-8)).sum()

        return action, log_prob

    def _select_action_eval(self, state: np.ndarray) -> torch.Tensor:
        """Select a deterministic action for evaluation (no exploration noise).

        Args:
            state (np.ndarray): current environment state

        Returns:
            torch.Tensor: selected action
        """
        self.last_noise = None

        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if state_t.dim() == 1:
            state_t = state_t.unsqueeze(0)

        mu, _, _ = self.networks["policy"](state_t)
        action = torch.tanh(mu).squeeze(0)

        if self._needs_rescale:
            action = action * self._scale + self._bias

        return action

    def training_step_rollout(self, batch: dict[str, torch.Tensor], step: int) -> dict[str, float]:
        """Run one PPO update step on a rollout minibatch.

        Args:
            batch (dict[str, torch.Tensor]): minibatch sampled from the rollout buffer
            step (int): current training step (for logging only)

        Returns:
            dict[str, float]: training metrics (losses + diagnostics)
        """
        self._sanity_check_networks()
        self._set_model_to_train()

        # move batch to device 
        states = batch["states"].to(self.device).float()
        actions = batch["actions"].to(self.device).float()

        logp_old = batch["log_probs_old"].to(self.device).float().view(-1)
        returns = batch["returns"].to(self.device).float().view(-1)
        adv = batch["advantages"].to(self.device).float().view(-1)

        # optional advantage clamp (used for testing)
        if self.adv_clip is not None:
            adv = torch.clamp(adv, -float(self.adv_clip), float(self.adv_clip))

        # normalize advantages within the rollout batch
        adv_raw = adv.detach()
        adv = (adv_raw - adv_raw.mean()) / (adv_raw.std(unbiased=False) + 1e-8)

        # exploration bookkeeping
        noises = batch.get("noises")
        if noises is not None:
            noises = noises.to(self.device).float()

        zs = batch.get("zs")
        if zs is not None:
            zs = zs.to(self.device).float()

        # evaluate behavior log-probs under current policy 
        logp, entropy, value, _ = self.evaluate_actions(states, actions, noises=noises, zs=zs)

        # PPO ratio
        log_ratio = logp - logp_old
        ratio = torch.exp(log_ratio)

        # clipped surrogate objective
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
        loss_policy = -torch.min(unclipped, clipped).mean()

        # value function loss 
        value_clip_active = False
        if self.clip_value_loss and "values_old" in batch:
            values_old = batch["values_old"].to(self.device).float().view(-1)
            value_clipped = values_old + torch.clamp(value - values_old, -self.value_clip_eps, self.value_clip_eps)
            value_clip_active = True

            loss_v1 = (value - returns).pow(2)
            loss_v2 = (value_clipped - returns).pow(2)
            loss_value = 0.5 * torch.max(loss_v1, loss_v2).mean()
        else:
            loss_value = F.mse_loss(value, returns)

        # entropy regularization 
        loss_entropy = -entropy.mean()

        # sum of losses
        loss = loss_policy + (self.vf_coef * loss_value) + (self.ent_coef * loss_entropy)

        self.optimizers["policy"].zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.networks["policy"].parameters(), self.max_grad_norm)
        self.optimizers["policy"].step()

        with torch.no_grad():
            approx_kl = (torch.exp(log_ratio) - 1 - log_ratio).mean()
            clip_frac = (torch.abs(ratio - 1.0) > self.clip_eps).float().mean()

            metrics: dict[str, float] = {
                "loss": float(loss.item()),
                "loss_policy": float(loss_policy.item()),
                "loss_value": float(loss_value.item()),
                "loss_entropy": float(loss_entropy.item()),
                "approx_kl": float(approx_kl.item()),
                "clip_frac": float(clip_frac.item()),
                "ratio_mean": float(ratio.mean().item()),
                "ratio_std": float(ratio.std(unbiased=False).item()),
                "ratio_max": float(ratio.max().item()),
                "adv_mean": float(adv.mean().item()),
                "adv_std": float(adv.std(unbiased=False).item()),
                "adv_raw_mean": float(adv_raw.mean().item()),
                "adv_raw_std": float(adv_raw.std(unbiased=False).item()),
                "returns_mean": float(returns.mean().item()),
                "returns_std": float(returns.std(unbiased=False).item()),
                "value_mean": float(value.mean().item()),
                "value_std": float(value.std(unbiased=False).item()),
                "value_clip_active": float(1.0 if value_clip_active else 0.0),
            }

            if noises is not None:
                metrics.update(
                    {
                        "noise_abs_mean": float(noises.abs().mean().item()),
                        "noise_std": float(noises.std(unbiased=False).item()),
                        "noise_max": float(noises.abs().max().item()),
                    }
                )

        return metrics

    # Done with main part of the Agent. Below are optional checkpointing methods and overrides of the off-policy interface.
    # ---------------------------------------------------------------------------

    def load_checkpoint_local(self, path: str | Path) -> int:
        path = Path(path)
        ckpt = torch.load(str(path), map_location=self.device)

        self.networks.load_state_dict(ckpt["networks_state_dict"])

        opt_state = ckpt.get("optimizers_state_dict")
        if opt_state is not None:
            for name, state in opt_state.items():
                if name in self.optimizers:
                    self.optimizers[name].load_state_dict(state)

        if "eval_win_ratio" in ckpt:
            self._eval_win_ratio = float(ckpt["eval_win_ratio"])

        if "selection_score" in ckpt:
            self._eval_best_score = float(ckpt["selection_score"])
            best_score_source = "selection_score(ckpt)"
        else:
            self._eval_best_score = -1e9
            best_score_source = "reset(-1e9)"

        desired_lr = float(getattr(self.agent_config, "policy_lr", 0.0))
        lr_overridden = False
        if desired_lr > 0.0 and "policy" in self.optimizers:
            try:
                for pg in self.optimizers["policy"].param_groups:
                    pg["lr"] = desired_lr
                lr_overridden = True
            except Exception as exc:
                logging.warning(f"[CKPT] could not override optimizer lr: {exc}")

        step = int(ckpt.get("step", 0))
        logging.info(
            f"[CKPT] loaded {path} (step={step}) "
            f"eval_win_ratio={getattr(self, '_eval_win_ratio', None)} "
            f"best_score={getattr(self, '_eval_best_score', None)} "
            f"best_score_source={best_score_source} "
            f"lr_override={'yes' if lr_overridden else 'no'} desired_lr={desired_lr}"
        )
        return step


    def save_checkpoint_local(
        self,
        artifact_name: str,
        step: int,
        avg_eval_reward: float,
        avg_eval_win_ratio: float,
        save_dir: str | Path = "checkpoints",
        selection_score: float | None = None,
        extra_metrics: dict | None = None,
    ) -> dict:
        base = Path(save_dir)
        ckpt_dir = base / artifact_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        if selection_score is None:
            selection_score = float(avg_eval_win_ratio)

        current_best = float(getattr(self, "_eval_best_score", -1e9))
        is_best = float(selection_score) > current_best
        if is_best:
            self._eval_best_score = float(selection_score)

        ckpt: dict = {
            "step": int(step),
            "agent_config": self.agent_config,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "networks_state_dict": self.networks.state_dict(),
            "optimizers_state_dict": {k: opt.state_dict() for k, opt in self.optimizers.items()},
            "eval_reward": float(avg_eval_reward),
            "eval_win_ratio": float(avg_eval_win_ratio),
            "selection_score": float(selection_score),
        }
        if extra_metrics is not None:
            ckpt["extra_metrics"] = dict(extra_metrics)

        step_path = ckpt_dir / f"step_{step}.pth"
        latest_path = ckpt_dir / "latest.pth"
        best_path = ckpt_dir / "best.pth"

        torch.save(ckpt, str(step_path))
        shutil.copy2(str(step_path), str(latest_path))
        if is_best:
            shutil.copy2(str(step_path), str(best_path))

        logging.info(f"[CKPT] saved : {step_path}")
        logging.info(f"[CKPT] latest: {latest_path}")
        logging.info(f"[CKPT] best?={is_best} selection_score={float(selection_score):.4f} (prev_best={current_best:.4f})")
        if is_best:
            logging.info(f"[CKPT] best : {best_path}")

        return {
            "step_path": str(step_path),
            "latest_path": str(latest_path),
            "best_path": str(best_path),
            "is_best": bool(is_best),
            "selection_score": float(selection_score),
        }


    def log_checkpoint_to_wandb(
        self,
        artifact_name: str,
        step: int,
        step_path: str,
        avg_eval_reward: float,
        avg_eval_win_ratio: float,
        is_best: bool,
    ) -> None:
        if wandb.run is None:
            return

        aliases = [f"step_{step}", "latest"]
        if is_best:
            aliases.append("best")

        art = wandb.Artifact(
            name=artifact_name,
            type="model",
            description="Trained PPO Agent (local checkpoint uploaded)",
            metadata={"step": int(step), "val_reward": float(avg_eval_reward), "win_ratio": float(avg_eval_win_ratio)},
        )
        art.add_file(step_path, name=f"{artifact_name}.pth")
        wandb.log_artifact(art, aliases=aliases)

    # Off-policy interface not used 
    def _update_policy_network(self, states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("PPO uses training_step_rollout(...)")

    def _update_critic_networks(
        self, states: torch.Tensor, actions: torch.Tensor, soft_bellmann_target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("PPO uses training_step_rollout(...)")

    def _train(
        self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor
    ) -> dict:
        raise NotImplementedError("PPO uses training_step_rollout(...)")