"""
    @fileoverview: Logger Utility Methods
"""

import os
import logging
from datetime import datetime
from .constants import LOGGING_FORMAT, LOGGING_DATEFMT, LOG_DIR

def setup_logger(log_level:str, enable_file_logging:bool=False, train:bool=True)->None:
    """Utility Method to setup and configure a logger instance

    Args:
        log_level (str): log level
        enable_file_logging (bool, optional): Flag to enable file based logging. Defaults to False.
    """
    logger = logging.getLogger("rl_logger")
    logger_level = getattr(logging, log_level, logging.INFO)
    logging.basicConfig(
        level=logger_level,
        format=LOGGING_FORMAT,
        datefmt=LOGGING_DATEFMT
    )
    if enable_file_logging:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if train:
            filename = f"training_{timestamp}.log"
        else:
            filename = f"evaluation_{timestamp}.log"
        out_dir = os.path.join(LOG_DIR, filename)
        file_handler = logging.FileHandler(out_dir,
                                             mode='a',
                                            encoding='utf-8'
                                           )
        file_handler.setLevel(logger_level)
        file_handler.setFormatter(logging.Formatter(LOGGING_FORMAT, datefmt=LOGGING_DATEFMT))
        logger.addHandler(file_handler) 
