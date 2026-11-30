import logging


def get_iglu_logger() -> logging.Logger:
    """Return the shared logger for the IGLU implementation.

    We keep the logger name stable across the refactor so any downstream
    logging configuration continues to match.
    """

    return logging.getLogger("model.lora_init_iglu")
