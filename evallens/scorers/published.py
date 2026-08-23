"""
published.py — the model-based baselines, as their authors computed them.

BERTScore, MoverScore, PRISM and BARTScore are learned metrics: neural models
that score a summary. Recomputing them here would need GPU weights and would
introduce a version-mismatch question ("is my BERTScore their BERTScore?")
that adds nothing to a judge study. The BARTScore release ships their scores
on exactly these 1,600 items, so those are used verbatim and attributed.

Consequence worth stating: these rows are reproducible from the published
artifact, not from this repository's code. That is a weaker form of
reproducibility than the deterministic and heuristic rows, and the report
labels the family accordingly.
"""

from __future__ import annotations

from ..data.summeval import PUBLISHED_METRICS
from ..harness.registry import REGISTRY, ScorerResult


def _make(metric: str):
    def fn(item) -> ScorerResult:
        if metric not in item.published:
            return ScorerResult(None, error=f"metric '{metric}' absent for this item")
        return ScorerResult(float(item.published[metric]), {"source": "published"})
    fn.__name__ = f"published_{metric}"
    return fn


def register_all(registry=REGISTRY, metrics=PUBLISHED_METRICS) -> None:
    for m in metrics:
        registry.add(f"pub_{m}", "model", _make(m), cost_per_item=0.0, version="published")
