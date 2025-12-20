"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging
import os

import gymnasium as gym
import torch
from agents import init_agent
from hockey.hockey_env import HockeyEnv
from utils.constants import ENTITY_NAME, EVALUATION_SEEDS, PROJECT_NAME
from utils.custom_parser import AgentConfig, EvalCLIParser
from utils.logger import setup_logger
from utils.wb import download_model_artifact
from configs.agents import Checkpoint
import wandb


def main() -> None:
    """Main logic for the model evaluation"""
    config = EvalCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = gym.make("Hockey-One-v0",  disable_env_checker=True)

    state, _ = env.reset()

    state_shape = env.observation_space.shape

    action_dim = env.action_space.shape

    logging.info(
        f"State space shape: {state_shape} | Action space dimension: {action_dim}")

    artifact_dir = download_model_artifact(
        artifact_name=config.agent_filename,
        run_path=config.run_path,
        tag=config.tag,
    )
    checkpoint_dict = torch.load(os.path.join(
        artifact_dir, f"{config.agent_filename}.pth"), weights_only=False)

    step = checkpoint_dict.pop("step", None)

    # these are all checkpoint models, eval automatically extracts the policy network
    state_dict = checkpoint_dict.get("networks_state_dict", None)
    if not state_dict:
        raise ValueError("No model state dicts found in the checkpoint.")

    agent_config: AgentConfig = checkpoint_dict.get("agent_config", None)
    if not agent_config:
        raise ValueError("No agent mode found in the checkpoint.")

    checkpoint = Checkpoint(**checkpoint_dict)

    agent = init_agent(
        agent_config=agent_config,
        opponent_config=config.opponent,
        state_dim=state_shape,
        action_dim=action_dim,
        train_env=None,
        eval_env=env,
    )

    agent.load_checkpoint(checkpoint=checkpoint)

    avg_reward, win_ratio = agent.eval(0, EVALUATION_SEEDS)
    return avg_reward, win_ratio

    # load agent from W&B


if __name__ == "__main__":
    # DON'T LOG ANYTHING TO W&B DURING EVALUATION
    with wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        mode="disabled",
        job_type="evaluation",
    ):
        main()
