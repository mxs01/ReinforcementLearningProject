"""
BaseClass for custom trained opponents in the Hockey environment.
"""

import torch
import numpy as np
from typing import Any, Literal
from hockey.hockey_env import Mode, spaces, HockeyEnv, register

from agents.registry import init_agent
from configs.agents import Checkpoint


class TrainedOpponent:
    def __init__(self, model_path: str, device: Literal["cuda", "cpu"] = "cuda"):
        self.device = device

        ckpt_dict = torch.load(model_path, map_location=self.device, weights_only=False)

        # stored by training, not needed for inference
        ckpt_dict.pop("step", None)

        # --- robust: ignore any extra keys that are not part of Checkpoint ---
        allowed = {
            "agent_config",
            "action_dim",
            "state_dim",
            "networks_state_dict",
            "optimizers_state_dict",
        }
        filtered = {k: ckpt_dict[k] for k in allowed if k in ckpt_dict}

        missing = allowed - set(filtered.keys())
        if missing:
            raise KeyError(
                f"Checkpoint at '{model_path}' is missing required keys: {sorted(missing)}. "
                f"Available keys: {sorted(list(ckpt_dict.keys()))}"
            )

        checkpoint = Checkpoint(**filtered)

        # cache a few fields for act()-logic
        self.agent_mode = getattr(checkpoint.agent_config, "agent_mode", None)
        self.use_tanh_squash = bool(getattr(checkpoint.agent_config, "use_tanh_squash", False))

        self.agent = init_agent(
            agent_config=checkpoint.agent_config,
            state_dim=checkpoint.state_dim,
            action_dim=checkpoint.action_dim,
            train_env=None,
            eval_env=None,
        )
        self.agent.load_checkpoint(checkpoint)
        self.agent.networks.to(self.device)
        self.agent.networks.eval()

        self.policy_network = self.agent.networks["policy"]

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        """
        Return an action in [-1, 1]^act_dim for the opponent (player two).

        PPO special-case:
          - policy network returns (mu, log_std, value)
          - we use deterministic mu (optionally tanh-squashed)

        Non-PPO:
          - assume policy network returns actions directly
          - if it returns tuple/list, take first element as best-effort
        """
        # obs is from env.obs_agent_two(): shape (18,) if keep_mode
        x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        out = self.policy_network(x)

        # PPO: ActorCritic forward returns (mu, log_std, value)
        if self.agent_mode == "PPO":
            if not isinstance(out, (tuple, list)) or len(out) < 1:
                raise RuntimeError(
                    "Expected PPO policy network to return (mu, log_std, value), "
                    f"got type={type(out)}"
                )
            mu = out[0]
            a = torch.tanh(mu) if self.use_tanh_squash else mu
            action = a.squeeze(0).detach().cpu().numpy()
            return np.clip(action, -1, 1)

        # Non-PPO: SAC might return (mu, log_std), TD3 might return action tensor
        if isinstance(out, (tuple, list)):
            out = out[0]  # best-effort: treat first element as deterministic action / mu

        # Apply tanh only if your config expects squashing; otherwise keep as-is
        a = torch.tanh(out) if self.use_tanh_squash else out
        action = a.squeeze(0).detach().cpu().numpy()
        return np.clip(action, -1, 1)



class HockeyEnv_TrainedOpponent(HockeyEnv):
    def __init__(self, model_path: str, mode: Mode = Mode.NORMAL, keep_mode: bool = True):
        super().__init__(mode=mode, keep_mode=keep_mode)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.opponent = TrainedOpponent(model_path, device=self.device)
        # opponent is player two; action_space for your agent is 4 (fx, fy, torque, shoot)
        self.action_space = spaces.Box(-1, +1, (4,), dtype=np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, Literal[False], dict[str, Any]]:
        ob2 = self.obs_agent_two()
        a2 = self.opponent.act(ob2)  # opponent acts as player two
        # your agent acts as player one: [fx, fy, torque, shoot]
        action2 = np.hstack([action, a2])
        return super().step(action2)


register("HockeyEnv-TrainedOpponent", entry_point="src.opponents.base:HockeyEnv_TrainedOpponent", kwargs={"mode": 0})
