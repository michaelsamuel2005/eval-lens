"""
telemetry.py — per-item evaluation records, written once and never edited.

An aggregate correlation is a summary of thousands of decisions, and the
interesting part of an evaluation is almost never the summary. It is the
twenty items where the judge and the human disagreed most, and you cannot
look at those unless something wrote them down at the time.

So every scorer call emits a record carrying: what was scored (a content hash,
not the text, so records stay small and comparable across runs), which scorer
and version produced it, what came out, how long it took, and any error. The
hash is what makes two runs comparable — if the input hash changes, the
comparison is invalid no matter how similar the numbers look.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


def content_hash(*parts: str) -> str:
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update((p or "").encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


@dataclass
class Record:
    run_id: str
    doc_id: str
    system_id: str
    input_hash: str
    scorer: str
    family: str
    version: str
    dimension: str | None
    value: float | None
    error: str | None
    latency_ms: float
    detail: dict = field(default_factory=dict)


class TelemetryWriter:
    """Append-only JSONL. Buffered, flushed on close, safe to use as a context manager."""

    def __init__(self, path: str | Path, run_id: str, buffer: int = 512,
                 truncate: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Default to a fresh file per run. Appending across runs silently mixes
        # records from different code versions into one file that later looks
        # like a single coherent evaluation.
        if truncate and self.path.exists():
            self.path.unlink()
        self.run_id = run_id
        self._buf: list[str] = []
        self._buffer = buffer
        self.count = 0

    def write(self, rec: Record) -> None:
        self._buf.append(json.dumps(asdict(rec), separators=(",", ":")))
        self.count += 1
        if len(self._buf) >= self._buffer:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        with open(self.path, "a") as fh:
            fh.write("\n".join(self._buf) + "\n")
        self._buf.clear()

    def __enter__(self) -> "TelemetryWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.flush()


def read(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p) as fh:
        return [json.loads(line) for line in fh if line.strip()]


class Timer:
    def __enter__(self):
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self._t) * 1000.0
