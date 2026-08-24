"""
assertions.py — pin the published numbers to the code that produced them.

This is the phish-lens drift pin, generalised. That project had a single test
asserting its prompt-injection recall stayed inside [0.75, 0.85], for one
reason: a number printed in a README is a claim, and a claim that can silently
change when someone edits a regex is not a measurement.

Here the same idea covers a whole report. `Pin` records an expected value with
a tolerance and a note saying where it is published; `check_report()` re-reads
the generated JSON and fails if reality has moved. CI runs it, so the README
and the code cannot disagree without the build going red.

Tolerance, and the mistake this module now refuses to let you make
-----------------------------------------------------------------
The tolerance is explicit and per-metric on purpose. A correlation over a fixed
corpus with a fixed seed should be exactly reproducible, so its tolerance is
tight; anything involving sampling gets a band wide enough to absorb the
sampling and no wider.

But a *counting* statistic — an accuracy, a rate, any k/n — has a resolution of
its own. Over 458 pairs it can only ever take the values 0, 1/458, 2/458, ...,
so a tolerance below 1/458 = 0.00218 admits exactly one value: it is an
equality test wearing a tolerance's clothes. Two pins in this repository were
written that way, and one of them duly went red on a machine whose linear
algebra library landed one held-out pair on the other side of a margin of
0.0007. The pin was not detecting drift. It was detecting its own construction.

So counting pins are built with `Pin.over_items(...)`, which takes `n_items`
and a slack expressed in *items*, and `audit_pins()` fails any pin whose
tolerance is finer than the metric can represent. Slack in items is also the
honest unit for the failure message: "3 items of 458" says what moved, where
"0.00655" says only that something did.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class Pin:
    path: str | tuple                # dotted path, or a tuple when a key contains "."
    expected: float
    tolerance: float
    published_in: str                # where a reader will see this number
    n_items: int | None = None       # set for k/n statistics; see over_items()

    @classmethod
    def over_items(cls, path: str | tuple, expected: float, n_items: int,
                   published_in: str, items_of_slack: int = 3) -> "Pin":
        """A pin on a k/n statistic, with the tolerance derived from n.

        `items_of_slack` is the number of individual items that may land on the
        other side of a decision boundary before the pin fires. Three is the
        default because it is wide enough to absorb the observed cross-platform
        spread of an optimiser-derived decision (one item) with room to spare,
        and narrow enough that any real change — a bug, a data swap, a
        different feature set — moves far more than that.

        Zero means exact: no slack at all, which is the right assertion for a
        rate with no iterative solver upstream of it. For any other value the
        budget carries an extra half item, because `expected` is written at
        display precision and a pinned 0.5983 is up to 0.00005 away from the
        0.598253 it stands for. Without that half item, "three items of slack"
        would quietly mean two and a bit, and the argument for the number would
        stop matching the arithmetic behind it.
        """
        if n_items <= 0:
            raise ValueError("n_items must be positive")
        tol = 0.0 if items_of_slack == 0 else (items_of_slack + 0.5) / n_items
        return cls(path, expected, tol, published_in, n_items)

    @property
    def resolution(self) -> float | None:
        """The smallest change this statistic can express, if it counts things."""
        return None if self.n_items is None else 1.0 / self.n_items

    def _parts(self) -> Sequence:
        return self.path if isinstance(self.path, tuple) else self.path.split(".")

    def resolve(self, report: dict) -> Any:
        node: Any = report
        for part in self._parts():
            node = node[int(part)] if isinstance(node, list) else node[part]
        return node

    def label(self) -> str:
        return ".".join(str(p) for p in self._parts())


class DriftError(AssertionError):
    pass


def audit_pins(pins: list[Pin]) -> list[str]:
    """Pins that cannot possibly hold: tolerance finer than the metric's own step.

    This is a test of the tests. It runs before the pins do, so a tolerance
    typed by hand at 0.002 on a statistic that moves in steps of 0.00218 is
    caught as the construction error it is, rather than surviving until some
    unlucky machine trips it.

    A tolerance of exactly zero is allowed and is not a mistake: it asserts
    equality, which is the right assertion for a statistic with no iterative
    solver anywhere upstream of it. The incoherent case is the one strictly
    between zero and one item — slack too small to admit any other value, and
    therefore slack in name only.
    """
    bad = []
    for p in pins:
        r = p.resolution
        if r is not None and 0 < p.tolerance < r:
            bad.append(
                f"{p.label()}: tolerance {p.tolerance:.5f} is finer than the "
                f"metric's resolution 1/{p.n_items} = {r:.5f} — this pin admits "
                f"a single value and will fire on rounding, not on drift")
    return bad


def check(pins: list[Pin], report: dict) -> list[str]:
    failures = audit_pins(pins)
    for p in pins:
        try:
            actual = float(p.resolve(report))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            failures.append(f"{p.label()}: cannot resolve ({type(exc).__name__}) "
                            f"— published in {p.published_in}")
            continue
        delta = abs(actual - p.expected)
        if delta > p.tolerance:
            extra = ""
            if p.n_items:
                extra = (f" = {delta * p.n_items:.1f} of {p.n_items} items, "
                         f"budget {max(p.tolerance * p.n_items - 0.5, 0):.0f}")
            failures.append(
                f"{p.label()}: {actual:.4f} vs pinned {p.expected:.4f} "
                f"(tolerance {p.tolerance:.5f}{extra}) "
                f"— published in {p.published_in}")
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
