# utils/logger.py
# A simple logger used by every module in the project.
# We use Python's built-in logging so output is consistent and easy to control.

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """
    Call this at the top of every module:
        from utils.logger import get_logger
        logger = get_logger(__name__)
    """
    logger = logging.getLogger(name)

    # Only add a handler if none exist — avoids duplicate log lines
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)

    logger.setLevel(logging.INFO)
    return logger
