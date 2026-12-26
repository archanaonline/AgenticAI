
import logging
import os

from pathlib import Path
from logging.handlers import RotatingFileHandler
from dotenv import load_dotenv


load_dotenv()


def setup_logging():

    project_root = (
        Path(__file__).resolve().parents[2]
    )

    log_directory = project_root / "logs"

    log_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    logger = logging.getLogger(
        "AgenticAICustomerSupport"
    )

    level = getattr(
        logging,
        os.getenv("LOG_LEVEL", "INFO").upper(),
        logging.INFO
    )

    logger.setLevel(level)

    if logger.handlers:

        return logger

    formatter = logging.Formatter(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | "
        "%(message)s"
    )

    file_handler = RotatingFileHandler(

        log_directory / "application.log",

        maxBytes=5 * 1024 * 1024,

        backupCount=3,

        encoding="utf-8"
    )

    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()

    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    logger.addHandler(console_handler)

    logger.propagate = False

    return logger


logger = setup_logging()
