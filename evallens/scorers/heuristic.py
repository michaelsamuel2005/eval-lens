"""
heuristic.py — cheap proxies, and the confounds that come with them.

Every scorer here is a surface statistic that correlates with quality on some
corpus for some reason that is not causal. Length correlates with relevance
because thorough summaries are longer; it also correlates with verbosity,
which humans penalise. Overlap with the source correlates with faithfulness;
it also correlates with copying.

They are included precisely because they are confounded. A language-model
judge that cannot beat `heur_word_count` on a dimension has not demonstrated
understanding of that dimension — it has demonstrated that it can count. That
comparison is the point of the study, and it needs the baselines present.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from ..harness.registry import REGISTRY, ScorerResult

_WORD = re.compile(r"[a-z0-9']+")
_SENT = re.compile(r"(?<=[.!?])\s+")


def _toks(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())


def _ngrams(toks: list[str], n: int) -> Counter:
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def word_count(item) -> ScorerResult:
    t = _toks(item.summary)
    return ScorerResult(float(len(t)), {"n_words": len(t)})


def sentence_count(item) -> ScorerResult:
    s = [x for x in _SENT.split((item.summary or "").strip()) if x.strip()]
    return ScorerResult(float(len(s)))


def mean_sentence_length(item) -> ScorerResult:
    s = [x for x in _SENT.split((item.summary or "").strip()) if x.strip()]
    if not s:
        return ScorerResult(0.0)
    return ScorerResult(sum(len(_toks(x)) for x in s) / len(s))


def type_token_ratio(item) -> ScorerResult:
    t = _toks(item.summary)
    return ScorerResult(len(set(t)) / len(t) if t else 0.0, {"n_words": len(t)})


def repetition_rate(item) -> ScorerResult:
    """Fraction of bigrams that are repeats. Higher = more degenerate, so negated."""
    bg = _ngrams(_toks(item.summary), 2)
    total = sum(bg.values())
    if total == 0:
        return ScorerResult(0.0)
    repeats = sum(c - 1 for c in bg.values() if c > 1)
    return ScorerResult(-repeats / total, {"bigrams": total, "repeats": repeats})


def _coverage(a: list[str], b: list[str], n: int) -> float:
    """Fraction of a's n-grams that appear in b."""
    ga, gb = _ngrams(a, n), _ngrams(b, n)
    if not ga:
        return 0.0
    return sum(min(c, gb.get(g, 0)) for g, c in ga.items()) / sum(ga.values())


def source_coverage_1(item) -> ScorerResult:
    return ScorerResult(_coverage(_toks(item.summary), _toks(item.source), 1))


def source_coverage_2(item) -> ScorerResult:
    """Bigram precision against the source: a crude faithfulness proxy."""
    return ScorerResult(_coverage(_toks(item.summary), _toks(item.source), 2))


def novel_bigram_rate(item) -> ScorerResult:
    """Bigrams absent from the source: abstractiveness, and hallucination risk."""
    return ScorerResult(1.0 - _coverage(_toks(item.summary), _toks(item.source), 2))


def reference_overlap_1(item) -> ScorerResult:
    return ScorerResult(_coverage(_toks(item.summary), _toks(item.reference), 1))


def compression_ratio(item) -> ScorerResult:
    src, summ = len(_toks(item.source)), len(_toks(item.summary))
    return ScorerResult(summ / src if src else 0.0)


def entropy(item) -> ScorerResult:
    t = _toks(item.summary)
    if not t:
        return ScorerResult(0.0)
    c = Counter(t)
    n = len(t)
    return ScorerResult(-sum((v / n) * math.log2(v / n) for v in c.values()))


def register_all(registry=REGISTRY) -> None:
    for name, fn in (
        ("heur_word_count", word_count),
        ("heur_sentence_count", sentence_count),
        ("heur_mean_sent_len", mean_sentence_length),
        ("heur_type_token_ratio", type_token_ratio),
        ("heur_repetition", repetition_rate),
        ("heur_source_coverage_1", source_coverage_1),
        ("heur_source_coverage_2", source_coverage_2),
        ("heur_novel_bigrams", novel_bigram_rate),
        ("heur_reference_overlap", reference_overlap_1),
        ("heur_compression", compression_ratio),
        ("heur_entropy", entropy),
    ):
        registry.add(name, "heuristic", fn, cost_per_item=0.0)
