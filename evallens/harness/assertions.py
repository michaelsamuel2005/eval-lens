"""
assertions.py — pin the published numbers to the code that produced them.

This is the phish-lens drift pin, generalised. That project had a single test
asserting its prompt-injection recall stayed inside [0.75, 0.85], for one
reason: a number printed in a README is a claim, and a claim that can silently
change when someone edits a regex is not a measurement.

Here the same idea covers a whole report. `pin()` records an expected value
with a tolerance and a note saying where it is published; `check_report()`
re-reads the generated JSON and fails if reality has moved. CI runs it, so the
README and the code cannot disagree without the build going red.

The tolerance is explicit and per-metric on purpose. Correlations computed
over a fixed corpus with a fixed seed should be exactly reproducible, so their
tolerance is tight; anything involving sampling gets a band wide enough to
absorb the sampling and no wider.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Pin:
    path: str                # dotted path into the report JSON
    expected: float
    tolerance: float
    published_in: str        # where a reader will see this number

    def resolve(self, report: dict) -> Any:
        node: Any = report
        for part in self.path.split("."):
            if isinstance(node, list):
                node = node[int(part)]
            else:
                node = node[part]
        return node


class DriftError(AssertionError):
    pass


def check(pins: list[Pin], report: dict) -> list[str]:
    failures = []
    for p in pins:
        try:
            actual = float(p.resolve(report))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            failures.append(f"{p.path}: cannot resolve ({type(exc).__name__}) "
                            f"— published in {p.published_in}")
            continue
        if abs(actual - p.expected) > p.tolerance:
            failures.append(
                f"{p.path}: {actual:.4f} vs pinned {p.expected:.4f} "
                f"(tolerance {p.tolerance}) — published in {p.published_in}")
    return failures


def check_report(pins: list[Pin], report_path: str | Path) -> None:
    path = Path(report_path)
    if not path.exists():
        raise DriftError(f"report {path} missing; run the study before checking pins")
    failures = check(pins, json.loads(path.read_text()))
    if failures:
        raise DriftError(
            f"{len(failures)} published number(s) have drifted from the code:\n  "
            + "\n  ".join(failures))
