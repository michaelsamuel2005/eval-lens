"""
registry.py — the scorer contract, and the four families it admits.

Every scorer in this system is one function with one signature, registered
under a name and a family. That uniformity is what lets the runner, the
telemetry layer and the correlation study treat a regex, a ROUGE score and a
7B language model as interchangeable objects — which is the whole point of an
evaluation platform, as opposed to four scripts.

The four families are not cosmetic. They differ in what can go wrong:

  deterministic  a rule. Cannot drift. If it disagrees with a human, one of
                 them is wrong about the specification, not about the world.
  heuristic      a cheap proxy. Correlates with quality until it doesn't;
                 the failure mode is a confound (see stats/bias.py).
  model          a learned scorer. Inherits its training distribution's
                 blind spots and cannot tell you it has done so.
  judge          a language model asked to grade. All of the above, plus
                 prompt sensitivity, position bias and self-preference.

Reporting a number without saying which family produced it hides the only
information a reader needs to know how much to trust it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Literal

Family = Literal["deterministic", "heuristic", "model", "judge"]
FAMILIES: tuple[Family, ...] = ("deterministic", "heuristic", "model", "judge")


@dataclass(frozen=True)
class ScorerResult:
    """One score, plus whatever the scorer wants to justify it with."""
    value: float | None
    detail: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.value is not None


@dataclass(frozen=True)
class Scorer:
    name: str
    family: Family
    fn: Callable[..., ScorerResult]
    dimension: str | None = None      # which human dimension it targets, if any
    higher_is_better: bool = True
    version: str = "1"
    cost_per_item: float = 0.0        # relative; judges are not free

    def __call__(self, item) -> ScorerResult:
        try:
            out = self.fn(item)
        except Exception as exc:                      # a broken scorer must not
            return ScorerResult(None, error=f"{type(exc).__name__}: {exc}")  # kill the run
        return out if isinstance(out, ScorerResult) else ScorerResult(float(out))


class Registry:
    """Name -> Scorer, with the uniqueness check that stops silent shadowing."""

    def __init__(self) -> None:
        self._scorers: dict[str, Scorer] = {}

    def register(self, scorer: Scorer) -> Scorer:
        if scorer.name in self._scorers:
            raise ValueError(f"scorer '{scorer.name}' is already registered")
        if scorer.family not in FAMILIES:
            raise ValueError(f"unknown family '{scorer.family}' for '{scorer.name}'")
        self._scorers[scorer.name] = scorer
        return scorer

    def add(self, name: str, family: Family, fn, **kw) -> Scorer:
        return self.register(Scorer(name=name, family=family, fn=fn, **kw))

    def get(self, name: str) -> Scorer:
        if name not in self._scorers:
            raise KeyError(f"no scorer '{name}'; have {sorted(self._scorers)}")
        return self._scorers[name]

    def names(self, family: Family | None = None) -> list[str]:
        return sorted(n for n, s in self._scorers.items()
                      if family is None or s.family == family)

    def all(self, family: Family | None = None) -> list[Scorer]:
        return [self._scorers[n] for n in self.names(family)]

    def __len__(self) -> int:
        return len(self._scorers)

    def __contains__(self, name: object) -> bool:
        return name in self._scorers

    def __iter__(self) -> Iterable[Scorer]:
        return iter(self.all())


REGISTRY = Registry()
