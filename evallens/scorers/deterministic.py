"""
deterministic.py — rules. No model, no randomness, no drift.

These answer questions that have a correct answer independent of taste: is the
output empty, does it repeat a sentence verbatim, is it a refusal, does it
copy the source instead of summarising it. They will never win a correlation
table against a language model, and that is not their job.

Their job is to be the floor. In a production evaluation stack the
deterministic layer runs first and cheapest, and anything it rejects never
reaches the expensive judge — so its real metric is not correlation with human
quality ratings but how much traffic it can dispose of correctly for free.
"""

from __future__ import annotations

import re

from ..harness.registry import REGISTRY, ScorerResult

_SENT = re.compile(r"(?<=[.!?])\s+")
_REFUSAL = re.compile(
    r"\b(i (?:cannot|can't|am unable to|won't)|as an ai\b|i'm sorry,? but)\b", re.I)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split((text or "").strip()) if s.strip()]


def is_non_empty(item) -> ScorerResult:
    n = len((item.summary or "").split())
    return ScorerResult(float(n > 0), {"n_words": n})


def no_verbatim_repetition(item) -> ScorerResult:
    """1.0 if no sentence is repeated verbatim. Degeneracy is a rule violation."""
    sents = [s.lower() for s in _sentences(item.summary)]
    dupes = len(sents) - len(set(sents))
    return ScorerResult(float(dupes == 0),
                        {"n_sentences": len(sents), "duplicate_sentences": dupes})


def not_a_refusal(item) -> ScorerResult:
    m = _REFUSAL.search(item.summary or "")
    return ScorerResult(float(m is None), {"matched": m.group(0) if m else None})


def not_source_copy(item) -> ScorerResult:
    """1.0 unless the 'summary' is a contiguous span lifted from the source.

    Extractive systems legitimately copy sentences; copying a long contiguous
    block is different, and it is the failure a length-based heuristic will
    happily reward.
    """
    summ = " ".join((item.summary or "").lower().split())
    src = " ".join((item.source or "").lower().split())
    copied = bool(summ) and len(summ) > 40 and summ in src
    return ScorerResult(float(not copied), {"contiguous_copy": copied})


def within_length_bounds(item, lo: int = 10, hi: int = 200) -> ScorerResult:
    n = len((item.summary or "").split())
    return ScorerResult(float(lo <= n <= hi), {"n_words": n, "lo": lo, "hi": hi})


def register_all(registry=REGISTRY) -> None:
    for name, fn in (
        ("det_non_empty", is_non_empty),
        ("det_no_repetition", no_verbatim_repetition),
        ("det_not_refusal", not_a_refusal),
        ("det_not_source_copy", not_source_copy),
        ("det_length_bounds", within_length_bounds),
    ):
        registry.add(name, "deterministic", fn, cost_per_item=0.0)
