"""
@fileoverview: Utility methods to interact with W&B Api like downloading model artifacts.
"""

import logging

from utils.constants import ALIASES, DOWNLOADED_MODELS_DIR

import wandb


def download_model_artifact(artifact_name: str, run_path: str, tag: ALIASES) -> str:
    """Utility Method to download model artifact from W&B.

    Args:
            artifact_name (str): Name of the model artifact.
            run_id (str): W&B run ID where the artifact is stored.
            entity (str): W&B entity name.
            project (str): W&B project name.
            output_path (str): Local path to store the downloaded artifact.

    Returns:
            str: Path to the downloaded artifact file.
    """
    api = wandb.Api()
    logging.info(f"Downloading artifact {artifact_name}:{tag} from run {run_path}...")
    run = api.run(run_path)

    artifact_path = f"{run.entity}/{run.project}/{artifact_name}:{tag}"
    logging.info(f"Artifact path: {artifact_path}")
    artifact = api.artifact(artifact_path)

    artifact_dir = artifact.download(root=DOWNLOADED_MODELS_DIR)
    return artifact_dir
