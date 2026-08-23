"""
regression.py — a checkpoint is not shippable because its headline improved.

The failure this guards against is the ordinary one: a fine-tune improves the
metric it was aimed at, ships, and quietly costs three points somewhere nobody
was looking. A regression suite makes "somewhere nobody was looking" into an
explicit list with explicit tolerances, and makes shipping a decision the CI
can refuse.

Two kinds of gate, because they fail differently:

  * **targeted** — the metric the change was supposed to move. Must improve by
    at least `min_delta`, or the change did not work.
  * **guard** — everything else. May drop by at most `max_regression`. These
    are the ones that catch the cost, and they are worth more than the
    targeted gate because nobody forgets to check the metric they care about.

The registry keeps every checkpoint's full metric set, so a regression can be
traced to the checkpoint that introduced it rather than discovered three
releases later.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Gate:
    metric: str
    kind: str                      # "targeted" | "guard"
    min_delta: float = 0.0         # targeted: required improvement
    max_regression: float = 0.01   # guard: tolerated drop
    higher_is_better: bool = True

    def check(self, baseline: float, candidate: float) -> dict:
        delta = (candidate - baseline) if self.higher_is_better else (baseline - candidate)
        if self.kind == "targeted":
            ok = delta >= self.min_delta
            reason = (f"improved by {delta:+.4f}, required {self.min_delta:+.4f}"
                      if ok else
                      f"only {delta:+.4f}, required {self.min_delta:+.4f}")
        else:
            ok = delta >= -self.max_regression
            reason = (f"moved {delta:+.4f}, tolerance {-self.max_regression:+.4f}"
                      if ok else
                      f"REGRESSED {delta:+.4f}, beyond tolerance {-self.max_regression:+.4f}")
        return {"metric": self.metric, "kind": self.kind, "baseline": baseline,
                "candidate": candidate, "delta": delta, "passed": ok, "reason": reason}


@dataclass
class Checkpoint:
    name: str
    metrics: dict
    config: dict = field(default_factory=dict)


class CheckpointRegistry:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.checkpoints: dict[str, Checkpoint] = {}
        if self.path and self.path.exists():
            for name, rec in json.loads(self.path.read_text()).items():
                self.checkpoints[name] = Checkpoint(name, rec["metrics"],
                                                    rec.get("config", {}))

    def add(self, name: str, metrics: dict, config: dict | None = None) -> Checkpoint:
        cp = Checkpoint(name, dict(metrics), dict(config or {}))
        self.checkpoints[name] = cp
        return cp

    def compare(self, baseline: str, candidate: str, gates: list[Gate]) -> dict:
        b, c = self.checkpoints[baseline], self.checkpoints[candidate]
        results, missing = [], []
        for g in gates:
            if g.metric not in b.metrics or g.metric not in c.metrics:
                missing.append(g.metric)
                continue
            results.append(g.check(b.metrics[g.metric], c.metrics[g.metric]))
        failed = [r for r in results if not r["passed"]]
        return {
            "baseline": baseline, "candidate": candidate,
            "gates_evaluated": len(results),
            # A gate whose metric is absent is a failure, not a pass. Silently
            # skipping it is how a suite stops covering what it claims to.
            "missing_metrics": missing,
            "results": results,
            "failed": failed,
            "shippable": not failed and not missing,
        }

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(
                {n: asdict(c) for n, c in self.checkpoints.items()}, indent=2))


def format_report(cmp: dict) -> str:
    lines = [f"{cmp['candidate']} vs {cmp['baseline']}: "
             f"{'SHIPPABLE' if cmp['shippable'] else 'BLOCKED'}"]
    for r in cmp["results"]:
        mark = "ok  " if r["passed"] else "FAIL"
        lines.append(f"  {mark} [{r['kind']:8}] {r['metric']:32} "
                     f"{r['baseline']:.4f} -> {r['candidate']:.4f}  {r['reason']}")
    for m in cmp["missing_metrics"]:
        lines.append(f"  FAIL [missing ] {m:32} not reported by both checkpoints")
    return "\n".join(lines)
