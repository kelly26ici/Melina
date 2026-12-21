# src/melina/config/logger.py

# =============================================================================
# Imports
# =============================================================================

# --- Standard Library --------------------------------------------------------
import inspect
import logging
import sys

# --- Third-Party -------------------------------------------------------------
from loguru import logger

# =============================================================================
# FILTER GET/healthz
# =============================================================================


class _HealthzFilter(logging.filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not ("/healthz" in msg and "200" in msg)


# =============================================================================
# Stdlib Logging Bridge
# =============================================================================


class InterceptHandler(logging.Handler):
    """Route stdlib logging records (Uvicorn, FastAPI, httpx, pywa) to Loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = inspect.currentframe(), 0
        while frame:
            filename = frame.f_code.co_filename
            is_logging = filename == logging.__file__
            is_frozen = "importlib" in filename and "_bootstrap" in filename
            if depth > 0 and not (is_logging or is_frozen):
                break
            frame = frame.f_back
            depth += 1
        logging.getLogger("uvicorn.access").addFilter(_HealthzFilter())
        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


# =============================================================================
# Configuration
# =============================================================================


def configure_logging(*, debug: bool = False, serialize: bool = False) -> None:
    """Configure Loguru and redirect standard library loggers into it."""
    level = "DEBUG" if debug else "INFO"

    # --- Loguru Sink ---------------------------------------------------------
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        serialize=serialize,
        backtrace=debug,
        diagnose=debug,
        enqueue=True,
    )

    # --- Intercept Stdlib & Uvicorn Loggers ----------------------------------
    logging.basicConfig(
        handlers=[InterceptHandler()],
        level=level,
        force=True,
    )

    logging.getLogger("uvicorn.access").addFilter(_HealthzFilter())

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv_logger = logging.getLogger(name)
        uv_logger.handlers.clear()
        uv_logger.propagate = True
