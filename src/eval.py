"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging
import os

import gymnasium as gym
import torch
from agents import AbstractAgent, init_agent
from hockey.hockey_env import HockeyEnv
from utils.constants import ENTITY_NAME, EVALUATION_SEEDS, PROJECT_NAME
from utils.custom_parser import AgentConfig, EvalCLIParser, EvalConfig
from utils.logger import setup_logger
from utils.wb import download_model_artifact

import wandb


def eval_agent(cfg: EvalConfig, agent: AbstractAgent) -> None:
    for idx, seed in EVALUATION_SEEDS:
        agent.eval()


def main() -> None:
    """Main logic for the model evaluation"""
    config = EvalCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = HockeyEnv()

    state, _ = env.reset()

    state_shape = env.observation_space.shape

    # continous action space
    if isinstance(env.action_space, gym.spaces.Box):
        action_dim = env.action_space.shape[0]
    # discrete action space
    else:
        action_dim = env.action_space.n

    logging.info(
        f"State space shape: {state_shape} | Action space dimension: {action_dim}")

    artifact_dir = download_model_artifact(
        artifact_name="dummy",
        run_path=config.run_path,
        tag=config.tag,
    )
    checkpoint = torch.load(os.path.join(
        artifact_dir, f"{config.agent_filename}.pth"), weights_only=False)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    if not state_dict:
        raise ValueError("No model state dict found in the checkpoint.")

    agent_config: AgentConfig = checkpoint.get("agent_config", None)
    if not agent_config:
        raise ValueError("No agent mode found in the checkpoint.")

    agent = init_agent(
        agent_config=agent_config,
        opponent_config=config.opponent,
        state_dim=state_shape,
        action_dim=action_dim,
        train_env=None,
        eval_env=env,
    )
    agent.load_state_dict(state_dict)
    agent.to(device)
    agent.set_model_to_eval()

    agent.eval(0, EVALUATION_SEEDS)
    return config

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
