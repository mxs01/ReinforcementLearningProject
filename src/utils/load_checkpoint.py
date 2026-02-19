import torch
from configs.agents import Checkpoint


def load_checkpoint(filepath: str) -> dict:
    """Load a checkpoint from a file.

    Args:
            filepath (str): Path to the checkpoint file.

    Returns:
            dict: Loaded checkpoint data.
    """
    checkpoint = torch.load(filepath, map_location=torch.device("cpu"))
    # Remove step if present, not needed for loading
    checkpoint.pop("step", None)
    return Checkpoint(**checkpoint)
