"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

from utils.custom_parser import EvalCLIParser


def main() -> None:
    """Main logic for the model evaluation"""
    config = EvalCLIParser().parse_to_dataclass()
    return config

    # load agent from W&B
