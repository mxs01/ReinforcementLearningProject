"""
	BaseClass for custom trained opponents in the Hockey environment.
"""

from abc import abstractmethod, ABC
import torch
import numpy as np

from hockey.hockey_env import gym, Mode, spaces, HockeyEnv, register


class TrainedOpponent:
    def __init__(self, model_path, device="cuda"):
        self.device = device
        self.model = torch.load(model_path, map_location=device)
        self.model.eval()

    @torch.no_grad()
    def act(self, obs):
        # obs is from env.obs_agent_two(): shape (18,) if keep_mode
        x = torch.tensor(obs, dtype=torch.float32,
                         device=self.device).unsqueeze(0)
        # expected shape (4,) with keep_mode
        action = self.model(x).cpu().numpy()[0]
        return np.clip(action, -1, 1)


class HockeyEnv_TrainedOpponent(HockeyEnv):
    def __init__(self, model_path, mode=Mode.NORMAL, keep_mode=True):
        super().__init__(mode=mode, keep_mode=keep_mode)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.opponent = TrainedOpponent(model_path, device=self.device)
        # opponent is player two; action_space for your agent is 4 (fx, fy, torque, shoot)
        self.action_space = self.spaces.Box(-1, +1, (4,), dtype=np.float32)

    def step(self, action):
        ob2 = self.obs_agent_two()
        a2 = self.opponent.act(ob2)  # opponent acts as player two
        # your agent acts as player one: [fx, fy, torque, shoot]
        action2 = np.hstack([action, a2])
        return super().step(action2)


register("HockeyEnv-TrainedOpponent",
         entry_point='src.opponents.base:HockeyEnv_TrainedOpponent',
         kwargs={'mode': 0, 'weak_opponent': False}
         )
