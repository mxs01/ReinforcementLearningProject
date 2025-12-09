"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

from utils.custom_parser import EvalCLIParser, EvalConfig


def parse_arguments() -> EvalConfig:
    """Utility Method to parse arguments from the CLI

    Returns:
        TrainingConfig: Dataclass containing all training configurations.
    """
    parser = EvalCLIParser()

    return parser.parse_to_dataclass()
