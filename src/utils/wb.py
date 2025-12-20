"""
@fileoverview: Utility methods to interact with W&B Api like downloading model artifacts.
"""

import logging

from utils.constants import DOWNLOADED_MODELS_DIR

import wandb


def download_model_artifact(artifact_name: str, run_path: str, tag: str) -> str:
    """Utility Method to download model artifact from W&B.

    Args:
            artifact_name (str): Name of the model artifact.
            run_path (str): W&B run path in the format "entity/project/run_id".
            tag (str): Alias tag of the artifact to download.

    Returns:
            str: Path to the downloaded artifact file.
    """
    api = wandb.Api()
    logging.info(
        f"Downloading artifact {artifact_name}:{tag} from run {run_path}...")
    run = api.run(run_path)

    artifact_path = f"{run.entity}/{run.project}/{artifact_name}:{tag}"
    logging.info(f"Artifact path: {artifact_path}")
    artifact = api.artifact(artifact_path)

    artifact_dir = artifact.download(root=DOWNLOADED_MODELS_DIR)
    return artifact_dir
