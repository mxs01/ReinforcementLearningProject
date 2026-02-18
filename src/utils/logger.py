"""
@fileoverview: Logger Utility Methods
"""

import logging
import os
from datetime import datetime

from .constants import LOGGING_DATEFMT, LOGGING_FORMAT, LOGS_DIR


def setup_logger(log_level: str, enable_file_logging: bool = True, train: bool = True) -> None:
    """Utility Method to setup and configure a logger instance

    Args:
        log_level (str): log level
        enable_file_logging (bool, optional): Flag to enable file based logging. Defaults to False.
    """
    logger = logging.getLogger()
    logger_level = getattr(logging, log_level, logging.INFO)
    logger.setLevel(logger_level)

    # logging.basicConfig is a no-op when the root logger already has handlers
    # (e.g. after wandb.init). Explicitly add a StreamHandler for stdout logging.
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logger_level)
        console_handler.setFormatter(logging.Formatter(LOGGING_FORMAT, datefmt=LOGGING_DATEFMT))
        logger.addHandler(console_handler)

    if enable_file_logging:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if train:
            filename = f"training_{timestamp}.log"
        else:
            filename = f"evaluation_{timestamp}.log"
        out_dir = os.path.join(LOGS_DIR, filename)
        file_handler = logging.FileHandler(out_dir, mode="a", encoding="utf-8")
        file_handler.setLevel(logger_level)
        file_handler.setFormatter(logging.Formatter(LOGGING_FORMAT, datefmt=LOGGING_DATEFMT))
        logger.addHandler(file_handler)
