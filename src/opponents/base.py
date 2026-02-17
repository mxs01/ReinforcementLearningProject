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
        checkpoint = Checkpoint(**ckpt_dict)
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
        # obs is from env.obs_agent_two(): shape (18,) if keep_mode
        x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        # expected shape (4,) with keep_mode
        # policy_network returns (mu, log_std) tuple for SAC; use mu as deterministic action
        output = self.policy_network(x)
        if isinstance(output, tuple):
            action = torch.tanh(output[0]).cpu().numpy()[0]  # mu is the first element
        else:
            action = output.cpu().numpy()[0]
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
