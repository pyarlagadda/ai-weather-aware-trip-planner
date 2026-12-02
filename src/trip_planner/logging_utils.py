"""Application-only progress logging; never logs prompts, headers, or secrets."""
import logging
import time
from collections.abc import Iterator
from typing import TypedDict
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger("trip_planner")


class StepTiming(TypedDict, total=False):
    result: str
    elapsed_seconds: float


def configure_logging(log_file: Path | None = None) -> None:
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s UTC | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    formatter.converter = time.gmtime
    handlers = [logging.StreamHandler()]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)


@contextmanager
def timed_step(name: str) -> Iterator[StepTiming]:
    started = time.perf_counter()
    info: StepTiming = {}
    logger.info("START | %s", name)
    try:
        yield info
    except BaseException as exc:
        logger.error("FAILED | %s | %.3fs | %s", name, time.perf_counter() - started, type(exc).__name__)
        raise
    else:
        info["elapsed_seconds"] = time.perf_counter() - started
        detail = info.get("result", "")
        logger.info("DONE | %s | %.3fs%s", name, info["elapsed_seconds"], f" | {detail}" if detail else "")
