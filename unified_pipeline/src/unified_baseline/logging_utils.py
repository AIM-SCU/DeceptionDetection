from __future__ import annotations

import logging
import sys


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    root = logging.getLogger()
    handler = next((item for item in root.handlers if getattr(item, "_unified_baseline_handler", False)), None)

    if handler is None:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        handler._unified_baseline_handler = True  # type: ignore[attr-defined]
        root.addHandler(handler)

    root.setLevel(level)
    logger = logging.getLogger("unified_baseline")
    logger.setLevel(level)
    return logger
