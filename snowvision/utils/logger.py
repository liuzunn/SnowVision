"""Structured logging for SnowVision."""

import logging
import sys


def setup_logger(
    name="snowvision",
    level=logging.INFO,
    fmt="%(asctime)s [%(levelname)-7s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.handlers:
        return logger
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
    logger.addHandler(handler)
    return logger


def get_logger(name=None):
    return logging.getLogger(name or "snowvision")
