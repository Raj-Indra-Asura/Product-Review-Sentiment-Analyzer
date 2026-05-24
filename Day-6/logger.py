# logger.py — Day 6
# Append a row to logs/results.csv for every analysis.

import csv
from datetime import datetime, timezone
from pathlib import Path

LOG_FILE = Path(__file__).parent / "logs" / "results.csv"
LOG_FILE.parent.mkdir(exist_ok=True)        # ensure the folder exists

# Header written only the first time the file is created.
_HEADER = ["timestamp", "prompt_version", "model",
           "review", "sentiment", "reason"]


def log_result(prompt_version: str, model: str,
               review: str, result: dict) -> None:
    """Append one analysis to results.csv (creates the file if needed)."""
    new_file = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(_HEADER)
        writer.writerow([
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            prompt_version,
            model,
            review,
            result.get("sentiment", ""),
            result.get("reason", ""),
        ])
