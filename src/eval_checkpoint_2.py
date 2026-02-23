"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

import logging
import os

import torch
from agents import init_agent
from opponents.utils import load_opponent_model
from utils.constants import ENTITY_NAME, EVALUATION_SEEDS, PROJECT_NAME
from configs import AgentConfig
from utils.custom_parser import EvalCLIParser
from utils.logger import setup_logger
from utils.wb import download_model_artifact
from configs.agents import Checkpoint
import wandb
from typing import Literal
import sys
from agents import AbstractAgent
from typing import Optional


def main(prefix: Literal["eval", "test"] = "eval", agent: Optional[AbstractAgent] = None) -> None:
    """Main logic for the model evaluation"""

    run_path_provided = "--run_path" in sys.argv

    if agent is None and not run_path_provided:
        raise ValueError("You must provide an agent or a run path.")

    config = EvalCLIParser().parse_to_dataclass()
    setup_logger(config.log_level, config.file_logging)

    eval_env = load_opponent_model(model_filename=config.opponent_model_filename, apply_custom_opponent=config.apply_custom_opponent)

    if agent is None:
        logging.info(f"No agent provided. Downloading model from the run_path: {config.run_path}")
        artifact_dir, downloaded_filename = download_model_artifact(
            artifact_name=config.agent_filename,
            run_path=config.run_path,
            tag=config.tag,
        )

        # Derive the target filename from run_path: take the part after the last "/"
        # and append ".pth".  E.g. "entity/project/DIST_SAC_agent-abc123.pth:v87"
        # becomes "DIST_SAC_agent-abc123.pth:v87.pth".
        target_filename = config.run_path.split("/")[-1] + ".pth"

        original_path = os.path.join(artifact_dir, downloaded_filename)
        target_path = os.path.join(artifact_dir, target_filename)
        os.rename(original_path, target_path)
        logging.info(f"Renamed '{downloaded_filename}' -> '{target_filename}'")

        checkpoint_dict = torch.load(target_path, weights_only=False)

        # TODO: Tidy this hacky part up
        # remove step from checkpoint dict to avoid conflicts
        checkpoint_dict.pop("step", None)

        # these are all checkpoint models, eval automatically extracts the policy network
        state_dict = checkpoint_dict.get("networks_state_dict", None)
        if not state_dict:
            raise ValueError("No model state dicts found in the checkpoint.")

        agent_config: AgentConfig = checkpoint_dict.get("agent_config", None)
        if not agent_config:
            raise ValueError("No agent mode found in the checkpoint.")

        checkpoint = Checkpoint(**checkpoint_dict)

        action_dim = checkpoint_dict.pop("action_dim", None)
        state_shape = checkpoint_dict.pop("state_dim", None)

        if state_shape != eval_env.observation_space.shape:
            logging.error(f"State shape from checkpoint {state_shape} does not match eval env {eval_env.observation_space.shape}. Using eval env shape.")
            raise ValueError("State shape mismatch between checkpoint and eval environment.")

        # Compare action_dim from checkpoint with eval env action space
        # Box spaces have .shape, Discrete spaces have .n
        env_action_shape = eval_env.action_space.shape
        env_action_n = getattr(eval_env.action_space, "n", None)
        if action_dim != env_action_shape and action_dim != env_action_n:
            logging.error(f"Action dim from checkpoint {action_dim} does not match eval env {env_action_shape} or {env_action_n}. Using eval env action dim.")
            raise ValueError("Action dim mismatch between checkpoint and eval environment.")

        logging.info(f"State space shape: {state_shape} | Action space dimension: {action_dim}")

        if action_dim is None:
            raise ValueError("No action_dim found in the checkpoint.")

        if state_shape is None:
            raise ValueError("No state_dim found in the checkpoint.")

        agent = init_agent(
            agent_config=agent_config,
            state_dim=state_shape,
            action_dim=action_dim,
            train_env=None,
            eval_env=eval_env,
        )

        agent.load_checkpoint(checkpoint=checkpoint)

    else:
        logging.info("Using passed agent for evaluation.")

    avg_reward, median_reward, std_reward, win_ratio, draw_ratio, losses_ratio = agent.eval(0, EVALUATION_SEEDS, prefix=prefix)
    return avg_reward, median_reward, std_reward, win_ratio, draw_ratio, losses_ratio


if __name__ == "__main__":
    # DON'T LOG ANYTHING TO W&B DURING EVALUATION
    with wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        mode="disabled",
        job_type="evaluation",
    ):
        main()
