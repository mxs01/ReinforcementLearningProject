"""
@author: Dominique Mayer
@fileoverview: PPO Agent implementation (on-policy Actor-Critic).
"""

import os
import shutil
import logging
from pathlib import Path
from dataclasses import asdict

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb

from agents.base import AbstractActorCriticAgent
from utils.pink_noise import PinkNoiseConfig, PinkNoiseProcess
from configs import PPOAgentConfig


class ActorCriticNetwork(nn.Module):
    """Shared backbone with actor (mu + global log_std) and critic (value)."""

    def __init__(self, state_dim: tuple, action_dim: tuple) -> None:
        super().__init__()
        act_dim = int(action_dim[0])

        self.mlp = nn.Sequential(
            nn.Linear(state_dim[0], 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        self.mu_head = nn.Linear(128, act_dim)
        self.value_head = nn.Linear(128, 1)

        # Global log_std (state-independent) -> more stable for PPO
        self.log_std = nn.Parameter(torch.ones(act_dim) * -0.5)

        # Optional: init last layers smaller (helps early stability)
        nn.init.orthogonal_(self.mu_head.weight, gain=0.01)
        nn.init.zeros_(self.mu_head.bias)

        nn.init.orthogonal_(self.value_head.weight, gain=0.1)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = self.mlp(states)
        mu = self.mu_head(latent)
        log_std = self.log_std.unsqueeze(0).expand_as(mu)  # [B, act_dim]
        value = self.value_head(latent)  # [B,1]
        return mu, log_std, value


def _tanh_squash_action_and_logprob(
    dist: torch.distributions.Normal,
    z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Tanh-squash and correct log_prob.

    a = tanh(z)
    log pi(a) = log pi(z) - sum log(1 - tanh(z)^2)

    Numerically stable identity:
    log(1 - tanh(z)^2) = 2 * (log(2) - z - softplus(-2z))
    """
    a = torch.tanh(z)

    logp_z = dist.log_prob(z)  # [B, act_dim]

    # torch-constant on correct device/dtype
    log2 = torch.log(torch.tensor(2.0, device=z.device, dtype=z.dtype))
    log_det = 2.0 * (log2 - z - F.softplus(-2.0 * z))  # [B, act_dim]

    logp = logp_z - log_det
    logp = logp.sum(dim=-1)  # [B,1]
    return a, logp


class PPOAgent(AbstractActorCriticAgent):
    def __init__(
        self,
        agent_config: PPOAgentConfig,
        state_dim: tuple,
        action_dim: tuple,
        train_env: gym.Env,
        eval_env: gym.Env,
    ) -> None:
        super().__init__(
            agent_config=agent_config,
            state_dim=state_dim,
            action_dim=action_dim,
            train_env=train_env,
            eval_env=eval_env,
        )

        self._register_component(
            "policy",
            ActorCriticNetwork,
            action_dim=action_dim,
            state_dim=state_dim,
            lr=agent_config.policy_lr,
        )

        # PPO: Adam (no weight decay)
        self.optimizers["policy"] = torch.optim.Adam(
            self.networks["policy"].parameters(), lr=agent_config.policy_lr
        )

        # Hyperparameters
        self.gamma = float(agent_config.gamma)
        self.gae_lambda = float(agent_config.gae_lambda)

        self.clip_eps = float(agent_config.clip_eps)
        self.ent_coef = float(agent_config.ent_coef)
        self.vf_coef = float(agent_config.vf_coef)

        self.ppo_epochs = int(agent_config.ppo_epochs)
        self.minibatch_size = int(agent_config.minibatch_size)
        self.max_grad_norm = float(agent_config.max_grad_norm)

        self.log_lower_bound = float(agent_config.log_lower_bound)
        self.log_upper_bound = float(agent_config.log_upper_bound)
        self.epsilon = float(agent_config.epsilon)

        self.use_tanh_squash = bool(agent_config.use_tanh_squash)
        self.target_kl = agent_config.target_kl  # None or float

        # Critic stability: default ON for sanity
        self.clip_value_loss = bool(getattr(agent_config, "clip_value_loss", True))
        self.value_clip_eps = float(getattr(agent_config, "value_clip_eps", self.clip_eps))

        # Optional Huber value loss (often more stable than pure MSE)
        self.use_huber_value_loss = bool(getattr(agent_config, "use_huber_value_loss", True))
        self.huber_delta = float(getattr(agent_config, "huber_delta", 10.0))

        self.use_pink_noise = bool(getattr(agent_config, "use_pink_noise", False))
        self.pink_scale = float(getattr(agent_config, "pink_scale", 0.0))
        self.pink_beta = float(getattr(agent_config, "pink_beta", 1.0))
        self.pink_scale_shoot = float(getattr(agent_config, "pink_scale_shoot", 0.0))
        self.pink_reset_on_done = bool(getattr(agent_config, "pink_reset_on_done", True))

        self._pink = None
        self.last_pink_noise = None  # will store the noise actually used for this action (ENV-space shift)

        # Advantage clamp: OFF by default (can kill learning). Keep optional.
        self.adv_clip = getattr(agent_config, "adv_clip", None)  # e.g. 10.0 or None

        self.debug_ppo = bool(getattr(agent_config, "debug_ppo", True))

        # --- action scaling for env bounds (IMPORTANT for Hockey shoot-dim etc.) ---
        act_dim = int(action_dim[0])

        # train_env might expose 8D action space (two players). We only control first act_dim dims.
        if hasattr(train_env, "action_space") and hasattr(train_env.action_space, "low"):
            low = np.asarray(train_env.action_space.low, dtype=np.float32).reshape(-1)
            high = np.asarray(train_env.action_space.high, dtype=np.float32).reshape(-1)

            if low.shape[0] < act_dim or high.shape[0] < act_dim:
                raise ValueError(f"Env action_space has dim {low.shape[0]} but agent act_dim={act_dim}")

            self._act_low = torch.tensor(low[:act_dim], device=self.device, dtype=torch.float32)
            self._act_high = torch.tensor(high[:act_dim], device=self.device, dtype=torch.float32)
        else:
            # fallback: assume [-1,1]
            self._act_low = torch.full((act_dim,), -1.0, device=self.device, dtype=torch.float32)
            self._act_high = torch.full((act_dim,), 1.0, device=self.device, dtype=torch.float32)

        self._scale = (self._act_high - self._act_low) / 2.0
        self._bias = (self._act_high + self._act_low) / 2.0

        if self.use_pink_noise and self.pink_scale > 0.0:
            # Important: we generate noise in ENV action space (same shape as env action)
            # Seed: reuse agent seed if you have it; otherwise None is fine.
            seed = getattr(agent_config, "seed", None)
            self._pink = PinkNoiseProcess(
                PinkNoiseConfig(
                    action_dim=int(self.action_dim[0]),
                    beta=self.pink_beta,
                    scale=self.pink_scale,
                    seed=seed,
                    reset_on_done=self.pink_reset_on_done,
                )
            )
        else:
            self._pink = None

        # if scale is exactly 1 and bias 0, env bounds are already [-1,1]
        self._needs_rescale = bool(torch.any(torch.abs(self._scale - 1.0) > 1e-6) or torch.any(torch.abs(self._bias) > 1e-6))

    # Off-policy interface not used
    def _update_policy_network(self, states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _update_critic_networks(
        self, states: torch.Tensor, actions: torch.Tensor, soft_bellmann_target: torch.Tensor, weights: torch.Tensor = None
    ):
        raise NotImplementedError

    def _dist_and_value(self, states: torch.Tensor):
        mu, log_std, value = self.networks["policy"](states)
        log_std = torch.clamp(log_std, min=self.log_lower_bound, max=self.log_upper_bound)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        return dist, value, mu, log_std

    def reset_exploration(self) -> None:
        """Call at episode reset to reset temporally correlated exploration."""
        if self._pink is not None and self.pink_reset_on_done:
            self._pink.reset()

    @torch.no_grad()
    def get_value(self, state: np.ndarray) -> np.ndarray:
        """
        Returns V(s) as scalar numpy.
        Expect: state shape (obs_dim,) or (1, obs_dim)
        """
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device)
        if state_t.dim() == 1:
            state_t = state_t.unsqueeze(0)
        _, value, _, _ = self._dist_and_value(state_t)
        return value.squeeze(0).squeeze(-1).detach().cpu().numpy()

    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor, pink_noises: torch.Tensor | None = None):
        """
        IMPORTANT CONTRACT:
        - `actions` are expected to be in *ENV SPACE* (i.e. exactly what was sent to env.step()).
        - We internally map env->[-1,1] if needed (for tanh-squash math).
        Returns:
          logp:    [B]
          entropy: [B]
          value:   [B]
        """
        dist, value, mu, log_std = self._dist_and_value(states)
        # --- PINK NOISE (Contribution) ---
        # pink_noises are stored in ENV space. We must convert to pre-space if we rescale for env.
        if pink_noises is not None:
            # shape safety: [B, act_dim]
            if pink_noises.dim() == 1:
                pink_noises = pink_noises.unsqueeze(0)

            if getattr(self, "_needs_rescale", False):
                eps_pre = pink_noises / self._scale.unsqueeze(0).clamp_min(1e-8)
            else:
                eps_pre = pink_noises

            std = log_std.exp()
            mu = mu + eps_pre
            dist = torch.distributions.Normal(mu, std)

        # --- Map ENV actions -> [-1,1] action space if we rescale for the env ---
        actions_env = actions
        if getattr(self, "_needs_rescale", False):
            actions = (actions_env - self._bias) / self._scale.clamp_min(1e-8)

        if self.use_tanh_squash:
            # Actions expected in [-1,1] for tanh-squash math
            a = torch.clamp(actions, -1.0 + self.epsilon, 1.0 - self.epsilon)
            z = torch.atanh(a)

            # log prob under squashed policy (a in [-1,1]) -> logp: [B]
            _, logp = _tanh_squash_action_and_logprob(dist, z)

            # Constant Jacobian correction for affine map a -> a_env
            if getattr(self, "_needs_rescale", False):
                log_scale = torch.log(self._scale.clamp_min(1e-8)).sum()
                logp = logp - log_scale  # [B]

            # Entropy proxy (base normal entropy) -> [B]
            entropy = dist.entropy().sum(dim=-1)
        else:
            # If you run without tanh, ensure the actor outputs env-space directly
            # OR set _needs_rescale=False. Here we treat `actions` as in the same
            # space as dist (after optional env->action mapping above).
            logp = dist.log_prob(actions).sum(dim=-1)     # [B]
            entropy = dist.entropy().sum(dim=-1)          # [B]

        dbg = {
            "mu_mean": mu.mean(),
            "mu_std": mu.std(unbiased=False),
            "log_std_mean": log_std.mean(),
            "log_std_std": log_std.std(unbiased=False),
            "std_mean": log_std.exp().mean(),
            "value_mean": value.mean(),
            "value_std": value.std(unbiased=False),
            "action_min": actions_env.amin(),
            "action_max": actions_env.amax(),
        }

        value = value.squeeze(-1)  # [B]
        return logp, entropy, value, dbg

    def _select_action_train(self, state: np.ndarray):
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device)
        if state_t.dim() == 1:
            state_t = state_t.unsqueeze(0)

        # base dist
        dist, value, mu, log_std = self._dist_and_value(state_t)
        std = log_std.exp() # shape [B, act_dim]

        # --- PINK NOISE (Contribution) ---
        eps_env_np = None
        if self._pink is not None:
            eps = self._pink.sample()  # (act_dim,) 
            if self.pink_scale_shoot is not None and self.pink_scale_shoot > 0.0 and eps.shape[0] >= 1:
                eps = eps.copy()
                eps[-1] *= (self.pink_scale_shoot / max(self.pink_scale, 1e-8))
            eps_env_np = eps

            eps_env = torch.tensor(eps, device=self.device, dtype=torch.float32).unsqueeze(0)  # [1, act_dim]
            if getattr(self, "_needs_rescale", False):
                eps_pre = eps_env / self._scale.unsqueeze(0).clamp_min(1e-8)
            else:
                eps_pre = eps_env

            mu_shifted = mu + eps_pre
            dist = torch.distributions.Normal(mu_shifted, std)

        self.last_pink_noise = eps_env_np  # None if disabled

        # sample
        z = dist.sample()

        if self.use_tanh_squash:
            action, log_prob = _tanh_squash_action_and_logprob(dist, z)
        else:
            action = z
            log_prob = dist.log_prob(action).sum(dim=-1)

        action = action.squeeze(0)
        log_prob = log_prob.squeeze(0)

        if getattr(self, "_needs_rescale", False):
            action_env = action * self._scale + self._bias
            log_scale = torch.log(self._scale.clamp_min(1e-8)).sum()
            log_prob = log_prob - log_scale
            return action_env, log_prob
        else:
            return action, log_prob

    def _select_action_eval(self, state: np.ndarray) -> torch.Tensor:
        """
        Deterministic eval action in ENV SPACE.
        """
        self.last_pink_noise = None # just to be sure
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device)
        if state_t.dim() == 1:
            state_t = state_t.unsqueeze(0)

        mu, _, _ = self.networks["policy"](state_t)
        action = torch.tanh(mu) if self.use_tanh_squash else mu
        action = action.squeeze(0)

        if getattr(self, "_needs_rescale", False):
            action = action * self._scale + self._bias

        return action

    def training_step_rollout(self, batch: dict, step: int) -> dict:
        self._sanity_check_networks()
        self._set_model_to_train()

        states  = batch["states"].to(self.device).float()
        actions = batch["actions"].to(self.device).float()               # ENV SPACE actions
        logp_old = batch["log_probs_old"].to(self.device).float().view(-1)  # [B]
        returns  = batch["returns"].to(self.device).float().view(-1)        # [B]
        adv      = batch["advantages"].to(self.device).float().view(-1)     # [B]

        if self.adv_clip is not None:
            adv = torch.clamp(adv, -float(self.adv_clip), float(self.adv_clip))

        adv_raw = adv
        adv = (adv_raw - adv_raw.mean()) / (adv_raw.std(unbiased=False) + 1e-8)

        pink_noises = batch.get("pink_noises", None)
        if pink_noises is not None:
            pink_noises = pink_noises.to(self.device).float()

        logp, entropy, value, dbg = self.evaluate_actions(states, actions, pink_noises=pink_noises)

        if os.environ.get("PPO_SHAPE_ASSERT", "0") == "1":
            assert logp.shape == logp_old.shape, f"logp {logp.shape} vs logp_old {logp_old.shape}"
            assert value.shape == returns.shape, f"value {value.shape} vs returns {returns.shape}"
            assert entropy.shape == logp.shape, f"entropy {entropy.shape} vs logp {logp.shape}"

        log_ratio = logp - logp_old
        ratio = torch.exp(log_ratio)

        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
        loss_policy = -torch.min(unclipped, clipped).mean()

        value_clip_active = False
        if self.clip_value_loss and "values_old" in batch:
            values_old = batch["values_old"].to(self.device).float().view(-1)
            value_clipped = values_old + torch.clamp(
                value - values_old, -self.value_clip_eps, self.value_clip_eps
            )
            value_clip_active = True

            if self.use_huber_value_loss:
                v1 = F.huber_loss(value, returns, delta=self.huber_delta, reduction="none")
                v2 = F.huber_loss(value_clipped, returns, delta=self.huber_delta, reduction="none")
                loss_value = torch.max(v1, v2).mean()
            else:
                loss_v1 = (value - returns).pow(2)
                loss_v2 = (value_clipped - returns).pow(2)
                loss_value = 0.5 * torch.max(loss_v1, loss_v2).mean()
        else:
            if self.use_huber_value_loss:
                loss_value = F.huber_loss(value, returns, delta=self.huber_delta)
            else:
                loss_value = F.mse_loss(value, returns)

        loss_entropy = -entropy.mean()
        loss = loss_policy + self.vf_coef * loss_value + self.ent_coef * loss_entropy

        self.optimizers["policy"].zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.networks["policy"].parameters(), self.max_grad_norm)
        self.optimizers["policy"].step()

        with torch.no_grad():
            approx_kl = (torch.exp(log_ratio) - 1 - log_ratio).mean()
            clip_frac = (torch.abs(ratio - 1.0) > self.clip_eps).float().mean()

            metrics = {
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
                "loss": float(loss.item()),
            }

            if pink_noises is not None:
                metrics.update({
                    "pink_noise_abs_mean": float(pink_noises.abs().mean().item()),
                    "pink_noise_std": float(pink_noises.std(unbiased=False).item()),
                })

            if self.debug_ppo:
                metrics.update(
                    {
                        "mu_mean": float(dbg["mu_mean"].item()),
                        "mu_std": float(dbg["mu_std"].item()),
                        "log_std_mean": float(dbg["log_std_mean"].item()),
                        "log_std_std": float(dbg["log_std_std"].item()),
                        "std_mean": float(dbg["std_mean"].item()),
                    }
                )

        wandb.log({f"train/{k}": v for k, v in metrics.items()}, step=step)
        return metrics
        
    def load_checkpoint_local(self, path: str | Path) -> int:
        """Resume training from a local .pth checkpoint."""
        path = Path(path)
        ckpt = torch.load(str(path), map_location=self.device)

        # --- restore networks ---
        self.networks.load_state_dict(ckpt["networks_state_dict"])

        # --- restore optimizers (but override LR afterwards) ---
        if "optimizers_state_dict" in ckpt:
            for name, opt_state in ckpt["optimizers_state_dict"].items():
                if name in self.optimizers:
                    self.optimizers[name].load_state_dict(opt_state)

        # Keep last eval_win_ratio (purely informational/backwards compat)
        if "eval_win_ratio" in ckpt:
            self._eval_win_ratio = float(ckpt["eval_win_ratio"])

        if "selection_score" in ckpt:
            self._eval_best_score = float(ckpt["selection_score"])
            best_score_source = "selection_score(ckpt)"
        else:
            self._eval_best_score = -1e9
            best_score_source = "reset(-1e9) [phase-metric mismatch]"

        # ✅ Force LR from current config (optimizer state can override it)
        desired_lr = float(getattr(self.agent_config, "policy_lr", 0.0))
        lr_overridden = False
        try:
            if "policy" in self.optimizers and desired_lr > 0:
                for pg in self.optimizers["policy"].param_groups:
                    pg["lr"] = desired_lr
                lr_overridden = True
        except Exception as e:
            logging.warning(f"[CKPT] could not override optimizer lr: {e}")

        step = int(ckpt.get("step", 0))
        logging.info(
            f"[CKPT] loaded {path} (step={step}) "
            f"eval_win_ratio={getattr(self,'_eval_win_ratio',None)} "
            f"best_score={getattr(self,'_eval_best_score',None)} "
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
        """
        Local checkpointing:
        checkpoints/{artifact_name}/step_{step}.pth
        checkpoints/{artifact_name}/latest.pth
        checkpoints/{artifact_name}/best.pth  (if best selection_score so far in this run)

        selection_score:
        - If provided, used to decide what "best" means.
        - If None, falls back to avg_eval_win_ratio (Phase A behavior).
        """
        base = Path(save_dir)
        ckpt_dir = base / artifact_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        if selection_score is None:
            selection_score = float(avg_eval_win_ratio)

        # best tracking (per run/seed) by selection_score
        current_best = float(getattr(self, "_eval_best_score", -1e9))
        is_best = float(selection_score) > current_best
        if is_best:
            self._eval_best_score = float(selection_score)

        ckpt = {
            "step": int(step),
            "agent_config": self.agent_config,  # keep dataclass for compatibility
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
        logging.info(
            f"[CKPT] best?={is_best} selection_score={float(selection_score):.4f} "
            f"(prev_best={current_best:.4f})"
        )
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
        """Optional: log the locally saved file as W&B artifact."""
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

    def _train(self, states, actions, rewards, next_states, dones, weights=None):
        raise NotImplementedError("Use training_step_rollout(...) for PPO.")
