from loguru import logger
import os
from pathlib import Path


def setup_logging(log_dir: str | os.PathLike = "logs", level: str = "INFO") -> None:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(Path(log_dir) / "cogperf.log", level=level, rotation="10 MB", retention="10 days")
    logger.add(lambda m: print(m, end=""), level=level)


__all__ = ["setup_logging", "logger"]
