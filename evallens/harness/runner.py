"""
runner.py — run every scorer over every item, once, and record what happened.

Deliberately boring. The runner's job is to be the part of the system nobody
has to think about: it does not know what a scorer is for, it does not skip
items that look uninteresting, and it does not swallow failures. A scorer that
raises produces a record with an error field and the run continues, because a
single malformed item should not destroy four hours of judge inference.

Caching is keyed on (scorer, version, input hash). That means re-running after
editing one prompt re-scores only what that prompt touches — which is what
makes iterating on a judge affordable — while a change to the *input* forces a
re-score, because reusing a score computed on different text is the quietest
way to publish a wrong number.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .registry import Registry, Scorer
from .telemetry import Record, TelemetryWriter, Timer, content_hash


@dataclass
class RunResult:
    run_id: str
    n_items: int
    n_scorers: int
    n_scores: int
    n_errors: int
    cache_hits: int
    telemetry_path: str

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class Cache:
    """(scorer, version, input_hash) -> value. JSON on disk, so it survives restarts."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self._d: dict[str, float | None] = {}
        if self.path and self.path.exists():
            self._d = json.loads(self.path.read_text())

    @staticmethod
    def key(scorer: Scorer, input_hash: str) -> str:
        return f"{scorer.name}@{scorer.version}:{input_hash}"

    def get(self, k: str):
        return self._d.get(k, KeyError)

    def put(self, k: str, v) -> None:
        self._d[k] = v

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._d))


def run(items, registry: Registry, *, run_id: str,
        scorers: list[str] | None = None,
        telemetry_path: str | Path = "reports/telemetry.jsonl",
        cache_path: str | Path | None = None,
        progress_every: int = 0) -> RunResult:
    chosen = [registry.get(n) for n in scorers] if scorers else registry.all()
    cache = Cache(cache_path)
    n_scores = n_errors = hits = 0

    with TelemetryWriter(telemetry_path, run_id) as tw:
        for idx, item in enumerate(items, 1):
            ih = content_hash(item.source, item.summary, item.reference)
            for sc in chosen:
                ck = Cache.key(sc, ih)
                cached = cache.get(ck)
                if cached is not KeyError:
                    value, err, detail, ms, hits = cached, None, {"cached": True}, 0.0, hits + 1
                else:
                    with Timer() as t:
                        res = sc(item)
                    value, err, detail, ms = res.value, res.error, res.detail, t.ms
                    if err is None:
                        cache.put(ck, value)
                n_scores += 1
                n_errors += err is not None
                tw.write(Record(
                    run_id=run_id, doc_id=item.doc_id, system_id=item.system_id,
                    input_hash=ih, scorer=sc.name, family=sc.family,
                    version=sc.version, dimension=sc.dimension, value=value,
                    error=err, latency_ms=round(ms, 3), detail=detail))
            if progress_every and idx % progress_every == 0:
                print(f"  {idx}/{len(items)} items", flush=True)

    cache.save()
    return RunResult(run_id, len(items), len(chosen), n_scores, n_errors,
                     hits, str(telemetry_path))
