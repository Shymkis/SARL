"""Structured CSV logging utilities for SARL experiments."""

import csv
import os
from datetime import datetime


class CSVLogger:
    """
    Simple append-mode CSV logger for per-episode experiment metrics.

    Usage:
        logger = CSVLogger(path, fieldnames=["episode", "goal_reached", ...])
        logger.log({"episode": 0, "goal_reached": 1, ...})
        logger.close()
    """

    def __init__(self, path: str, fieldnames: list):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.fieldnames = fieldnames
        self._file = open(path, 'w', newline='')
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        self._writer.writeheader()

    def log(self, row: dict) -> None:
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def make_run_dir(base_dir: str, prefix: str = "run") -> str:
    """Create a timestamped run directory and return its path."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(base_dir, f"{prefix}_{ts}")
    os.makedirs(path, exist_ok=True)
    return path


def lambda_to_str(lam: float) -> str:
    """
    Stable, unambiguous filename component for a lambda value.
    e.g. -0.75 → 'm0_75', +0.5 → 'p0_5', 0.0 → 'p0_0'
    """
    sign = "p" if lam >= 0 else "m"
    return f"{sign}{abs(lam):.2f}".replace(".", "_")
