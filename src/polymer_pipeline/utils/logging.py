"""Logging configuration for the package.

Use module-level loggers via :func:`get_logger`; never ``print`` in the package
(ENGINEERING_STANDARDS.md §6). :func:`configure_logging` sets up a single stream handler
on the package root logger and is safe to call more than once (it is idempotent).
"""

from __future__ import annotations

import logging

_PACKAGE_ROOT = "polymer_pipeline"
_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int | str = logging.INFO) -> None:
    """Attach a stream handler to the package root logger.

    Idempotent: repeated calls update the level but do not stack duplicate handlers, so
    entry points can call this freely without multiplying log lines.

    Args:
        level: Logging level (``logging.INFO`` or a name like ``"INFO"``).
    """
    logger = logging.getLogger(_PACKAGE_ROOT)
    logger.setLevel(level)

    for handler in logger.handlers:
        if getattr(handler, "_polymer_pipeline_handler", False):
            handler.setLevel(level)
            return

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(fmt=_DEFAULT_FORMAT, datefmt=_DEFAULT_DATEFMT))
    handler.setLevel(level)
    # Tag so we can recognize (and avoid duplicating) our own handler on re-entry.
    handler._polymer_pipeline_handler = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    # Let records propagate no further than our configured handler by default.
    logger.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger namespaced under the package root.

    Args:
        name: Usually ``__name__`` of the calling module.

    Returns:
        A :class:`logging.Logger`. If it falls outside the package namespace it is
        returned unchanged; loggers under ``polymer_pipeline`` inherit the shared handler.
    """
    return logging.getLogger(name)
