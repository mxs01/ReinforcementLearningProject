"""Batch evaluation of multiple W&B artifact versions.

Iterates over a range of artifact version tags (v0, v1, ..., vN),
downloads each checkpoint, evaluates it, and writes all metrics to a CSV file.

Usage:
    python3 src/eval_versions.py \
        --run_path "reinforcement_learningws25/HockeyRLAgent/DISTRIBUTIONAL_SAC_main_agent-qzjmx4dc.pth" \
        --start_version 0 \
        --end_version 87 \
        --output_csv logs/eval_results.csv
"""

import argparse
import csv
import logging
import os
import traceback

import torch
import wandb

from agents import init_agent
from configs import AgentConfig
from configs.agents import Checkpoint
from opponents.utils import load_opponent_model
from utils.constants import ENTITY_NAME, EVALUATION_SEEDS, PROJECT_NAME
from utils.logger import setup_logger
from utils.wb import download_model_artifact

CSV_COLUMNS = [
    "model_name",
    "version",
    "avg_reward",
    "median_reward",
    "std_reward",
    "win_ratio",
    "draw_ratio",
    "losses_ratio",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch evaluation of W&B artifact versions.")
    parser.add_argument(
        "--run_path",
        type=str,
        required=True,
        help="Base artifact path without tag, e.g. 'entity/project/artifact_name'.",
    )
    parser.add_argument("--start_version", type=int, required=True, help="Start version (inclusive).")
    parser.add_argument("--end_version", type=int, required=True, help="End version (inclusive).")
    parser.add_argument(
        "--output_csv",
        type=str,
        default="logs/eval_results.csv",
        help="Output CSV file path (default: logs/eval_results.csv).",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (default: INFO).",
    )
    args = parser.parse_args()
    # Strip any existing version tag (:vN) from run_path so versions are added dynamically
    base_path = args.run_path.split(":")[0]
    args.run_path = base_path
    # Derive agent_filename from run_path: last segment after "/"
    args.agent_filename = base_path.split("/")[-1]
    return args


def evaluate_version(
    run_path: str,
    agent_filename: str,
    tag: str,
    eval_env,
) -> tuple[float, float, float, float, float, float]:
    """Download, load and evaluate a single artifact version.

    Args:
        run_path: Base artifact path (without tag).
        agent_filename: W&B artifact name.
        tag: Version tag, e.g. 'v42'.
        eval_env: Pre-loaded evaluation environment (reused across versions).

    Returns:
        (avg_reward, median_reward, std_reward, win_ratio, draw_ratio, losses_ratio)
    """
    run_path_with_tag = f"{run_path}:{tag}"

    artifact_dir, downloaded_filename = download_model_artifact(
        artifact_name=agent_filename,
        run_path=run_path_with_tag,
        tag=tag,
    )

    # Rename downloaded file: "entity/project/artifact:vN" -> "artifact:vN.pth"
    target_filename = run_path_with_tag.split("/")[-1] + ".pth"
    original_path = os.path.join(artifact_dir, downloaded_filename)
    target_path = os.path.join(artifact_dir, target_filename)
    os.rename(original_path, target_path)
    logging.info(f"Renamed '{downloaded_filename}' -> '{target_filename}'")

    checkpoint_dict = torch.load(target_path, weights_only=False)

    checkpoint_dict.pop("step", None)

    state_dict = checkpoint_dict.get("networks_state_dict", None)
    if not state_dict:
        raise ValueError("No model state dicts found in the checkpoint.")

    agent_config: AgentConfig = checkpoint_dict.get("agent_config", None)
    if not agent_config:
        raise ValueError("No agent config found in the checkpoint.")

    checkpoint = Checkpoint(**checkpoint_dict)

    action_dim = checkpoint_dict.pop("action_dim", None)
    state_shape = checkpoint_dict.pop("state_dim", None)

    if state_shape != eval_env.observation_space.shape:
        raise ValueError(f"State shape mismatch: checkpoint {state_shape} vs env {eval_env.observation_space.shape}")

    env_action_shape = eval_env.action_space.shape
    env_action_n = getattr(eval_env.action_space, "n", None)
    if action_dim != env_action_shape and action_dim != env_action_n:
        raise ValueError(f"Action dim mismatch: checkpoint {action_dim} vs env {env_action_shape} / {env_action_n}")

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

    avg_reward, median_reward, std_reward, win_ratio, draw_ratio, losses_ratio = agent.eval(0, EVALUATION_SEEDS)
    return avg_reward, median_reward, std_reward, win_ratio, draw_ratio, losses_ratio


def main() -> None:
    args = parse_args()
    setup_logger(args.log_level, enable_file_logging=False)

    logging.info(f"Batch evaluation: {args.agent_filename} from v{args.start_version} to v{args.end_version}")
    logging.info(f"Output CSV: {args.output_csv}")

    # Load opponent environment once and reuse for all versions
    eval_env = load_opponent_model(model_filename="SAC.pth", apply_custom_opponent=False)

    # Ensure output directory exists
    output_dir = os.path.dirname(args.output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    results: list[dict] = []
    n_success = 0
    n_skipped = 0

    for version in range(args.start_version, args.end_version + 1):
        tag = f"v{version}"
        model_name = f"{args.run_path.split('/')[-1]}:{tag}.pth"

        logging.info("=" * 72)
        logging.info(f"Evaluating version {tag} ({version - args.start_version + 1}/{args.end_version - args.start_version + 1})")
        logging.info("=" * 72)

        try:
            avg_reward, median_reward, std_reward, win_ratio, draw_ratio, losses_ratio = evaluate_version(
                run_path=args.run_path,
                agent_filename=args.agent_filename,
                tag=tag,
                eval_env=eval_env,
            )
            results.append(
                {
                    "model_name": model_name,
                    "version": tag,
                    "avg_reward": f"{avg_reward:.4f}",
                    "median_reward": f"{median_reward:.4f}",
                    "std_reward": f"{std_reward:.4f}",
                    "win_ratio": f"{win_ratio:.4f}",
                    "draw_ratio": f"{draw_ratio:.4f}",
                    "losses_ratio": f"{losses_ratio:.4f}",
                }
            )
            n_success += 1

        except Exception:
            logging.warning(f"Failed to evaluate {tag}. Skipping.")
            logging.warning(traceback.format_exc())
            results.append(
                {
                    "model_name": model_name,
                    "version": tag,
                    "avg_reward": "",
                    "median_reward": "",
                    "std_reward": "",
                    "win_ratio": "",
                    "draw_ratio": "",
                    "losses_ratio": "",
                }
            )
            n_skipped += 1

    # Append to CSV (write header only if file doesn't exist or is empty)
    file_exists = os.path.isfile(args.output_csv) and os.path.getsize(args.output_csv) > 0
    with open(args.output_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerows(results)

    logging.info("=" * 72)
    logging.info(f"Batch evaluation complete.")
    logging.info(f"  Evaluated: {n_success}/{n_success + n_skipped}")
    logging.info(f"  Skipped:   {n_skipped}/{n_success + n_skipped}")
    logging.info(f"  CSV saved: {args.output_csv}")
    logging.info("=" * 72)


if __name__ == "__main__":
    with wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        mode="disabled",
        job_type="batch_evaluation",
    ):
        main()
