"""
rag.py — retrieval, and what happens to grounding checks when it degrades.

A grounding detector is only as good as the context it is handed. Every number
in the detector study assumed the *oracle* context — the exact passage the
model was given. Production never has that: it has whatever the retriever
returned, which is sometimes the right passage, often a related one, and
occasionally nothing useful.

So this module builds a real retriever over the corpus and re-runs grounding
detection against what it returns. The question is not "does RAG help" in the
abstract; it is at what retrieval quality a groundedness check stops being
evidence and starts being noise — and whether it fails loudly or quietly.

Retrieval is TF-IDF cosine over the source passages: a strong classical
baseline, CPU-only, and the same LSA-family representation the taxonomy study
uses. A dense retriever would rank better; the degradation *curve* is the
object of study, and it is produced by deliberately corrupting retrieval, so
the starting point matters less than it looks.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class TfidfRetriever:
    """Cosine over TF-IDF. Small, exact, no index approximation to explain away."""

    def __init__(self, doc_ids: list[int], docs: list[str]) -> None:
        self.doc_ids = list(doc_ids)
        self.vec = TfidfVectorizer(sublinear_tf=True, min_df=1, max_df=0.8,
                                   ngram_range=(1, 2), stop_words="english")
        self.M = self.vec.fit_transform(docs)
        self.docs = list(docs)
        self._pos = {d: i for i, d in enumerate(self.doc_ids)}

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        q = self.vec.transform([query or ""])
        sims = linear_kernel(q, self.M).ravel()
        top = np.argsort(-sims)[:k]
        return [(self.doc_ids[i], float(sims[i])) for i in top]

    def text(self, doc_id: int) -> str:
        return self.docs[self._pos[doc_id]]


def build_context(retriever: TfidfRetriever, query: str, true_id: int,
                  mode: str, k: int = 3, rng=None) -> str:
    """Assemble the context a grounding check will be given, under one regime.

    The regimes are a deliberate ladder from perfect to useless, so the
    detector's response can be read as a curve rather than a pair of points:

      oracle        the passage the model actually saw
      top1 / topk   what the retriever returns for the prompt
      topk_no_gold  the retriever's results with the true passage removed —
                    the realistic failure, where retrieval is confidently wrong
      random        an unrelated passage: retrieval has failed and nothing says so
      empty         no context at all, the honest floor
    """
    if mode == "oracle":
        return retriever.text(true_id)
    if mode == "empty":
        return ""
    if mode == "random":
        rng = rng or np.random.default_rng(0)
        other = [d for d in retriever.doc_ids if d != true_id]
        return retriever.text(other[int(rng.integers(len(other)))])
    hits = retriever.search(query, k=max(k, 6))
    ids = [d for d, _ in hits]
    if mode == "top1":
        return retriever.text(ids[0])
    if mode == "topk":
        return "\n\n".join(retriever.text(d) for d in ids[:k])
    if mode == "topk_no_gold":
        keep = [d for d in ids if d != true_id][:k]
        return "\n\n".join(retriever.text(d) for d in keep)
    raise ValueError(f"unknown retrieval mode '{mode}'")


class AbstainGuardrail:
    """Flag-or-abstain wrapper: the operational form of a detector score.

    A detector emits a number; a system has to act. This turns the number into
    one of three decisions at a chosen false-positive budget — deliver, flag
    for review, or withhold — and reports the coverage that buys, because the
    interesting question is never accuracy alone but accuracy at a coverage a
    product can live with.
    """

    def __init__(self, flag_threshold: float, withhold_threshold: float) -> None:
        if withhold_threshold < flag_threshold:
            raise ValueError("withhold threshold must be at or above the flag threshold")
        self.flag_threshold = flag_threshold
        self.withhold_threshold = withhold_threshold

    def decide(self, score: float) -> str:
        if score >= self.withhold_threshold:
            return "withhold"
        if score >= self.flag_threshold:
            return "review"
        return "deliver"

    def evaluate(self, y_true, scores) -> dict:
        y = np.asarray(y_true, dtype=float)
        s = np.asarray(scores, dtype=float)
        decisions = np.array([self.decide(v) for v in s])
        out = {"flag_threshold": self.flag_threshold,
               "withhold_threshold": self.withhold_threshold,
               "n": int(y.size)}
        for d in ("deliver", "review", "withhold"):
            m = decisions == d
            out[d] = {"n": int(m.sum()), "share": float(m.mean()),
                      "hallucination_rate": float(y[m].mean()) if m.any() else None}
        delivered = decisions == "deliver"
        out["delivered_coverage"] = float(delivered.mean())
        out["hallucination_reaching_the_user"] = (
            float(y[delivered].sum() / max(y.sum(), 1)))
        out["base_rate"] = float(y.mean())
        out["risk_reduction"] = (
            1 - (float(y[delivered].mean()) / float(y.mean()))
            if delivered.any() and y.mean() > 0 else None)
        return out
