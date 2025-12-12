"""@fileoverview: This module contains the training logic and the arguments parser for the training script."""

from utils.custom_parser import EvalCLIParser


def eval_agent(agent_name: str) -> None:
    pass


def main() -> None:
    """Main logic for the model evaluation"""
    config = EvalCLIParser().parse_to_dataclass()
    return config

    # load agent from W&B
