"""Evaluation helpers. The test-set guard lives here so every script uses it."""
from datetime import date

from rumor_tracer.paths import TEST_LOG


def guard_test_access(split: str, final: bool, run: str, who: str = "?") -> None:
    if split != "test":
        return
    if not final:
        raise SystemExit("Test split is locked. Tune on dev; use --final only for the agreed last run.")
    with open(TEST_LOG, "a", encoding="utf-8") as f:
        f.write(f"| {date.today()} | {run} | {who} | |\n")
