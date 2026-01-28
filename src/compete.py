"""
@fileoverview: Networking functionality to connect to the competition server and run the agent.
"""

import os
import torch
import numpy as np
from hockey.hockey_env import gym
from comprl.client.agent import Agent
from comprl.client import launch_client
from agents import init_agent
from configs import Checkpoint
from utils.custom_parser import CompetitionCLIParser
from dotenv import load_dotenv


load_dotenv()


class CompetitionAgentWrapper(Agent):
    def __init__(self, path_downloaded_models_dir: str, model_filename: str):
        super().__init__()
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model_file = f"{model_filename}.pth"
        model_path = os.path.join(path_downloaded_models_dir, self.model_file)

        checkpoint_dict = torch.load(
            model_path, map_location=self.device, weights_only=False)

        checkpoint_dict.pop("step", None)

        agent_config = checkpoint_dict.get("agent_config")
        if not agent_config:
            raise ValueError("Checkpoint missing 'agent_config'.")

        checkpoint = Checkpoint(**checkpoint_dict)

        env = gym.make("Hockey-One-v0", disable_env_checker=True)
        state_dim = env.observation_space.shape
        action_dim = env.action_space.shape
        env.close()

        self.model = init_agent(
            agent_config=agent_config,
            state_dim=state_dim,
            action_dim=action_dim,
            train_env=None,
            eval_env=None,
        )

        self.model.load_checkpoint(checkpoint=checkpoint)
        self.model._set_model_to_eval()

    def get_step(self, obv: list[float]) -> list[float]:
        obs = np.array(obv, dtype=np.float32)
        obs_tensor = torch.tensor(
            obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.model.select_action(state=obs_tensor)

        if isinstance(action, np.ndarray):
            return action.flatten().tolist()
        return action.detach().cpu().flatten().tolist()

    def on_start_game(self, game_id: int) -> None:
        print(f"Starting game {game_id}")

    def on_end_game(self, result: bool, stats: list[float]) -> None:
        text_result = "won" if result else "lost"
        print(
            f"Game ended: {text_result} with my score: {stats[0]} against the opponent with score: {stats[1]}")


# Function to initialize the agent.  This function is used with `launch_client` below,
# to lauch the client and connect to the server.
def initialize_agent(agent_args: list[str]) -> Agent:
    # # Use argparse to parse the arguments given in `agent_args`.
    parser = CompetitionCLIParser()
    args = parser.parse_args(agent_args)

    print("Initializing competition agent with the following parameters:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")

    # # Initialize the agent based on the arguments.
    agent: Agent = CompetitionAgentWrapper(**vars(args))

    # # And finally return the agent.
    return agent


def main() -> None:
    """Entry point for competition agent"""

    TOKEN = os.environ.get("COMPRL_ACCESS_TOKEN", None)
    PORT = os.environ.get("COMPRL_SERVER_PORT", None)
    HOST = os.environ.get("COMPRL_SERVER_URL", None)
    if not HOST:
        raise ValueError(
            "COMPRL_SERVER_URL environment variable not set. Please set it to the competition server URL.")
    if not PORT:
        raise ValueError(
            "COMPRL_SERVER_PORT environment variable not set. Please set it to the competition server port.")
    if not TOKEN:
        raise ValueError(
            "COMPRL_TOKEN environment variable not set. Please set it to your competition access token.")
    launch_client(initialize_agent)


if __name__ == "__main__":
    main()
