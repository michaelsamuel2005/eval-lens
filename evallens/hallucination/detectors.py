"""
detectors.py — sentence-level hallucination detectors, none of which need a GPU.

Two families, and the contrast between them is the point of the study.

**Grounding detectors** ask: is this sentence supported by the context the
model was given? They need the source, which a RAG system always has, and they
are the natural fit when the question is faithfulness to retrieved material.

**Consistency detectors** ask: do other generations agree with this sentence?
They need no source at all — SelfCheckGPT's central claim is that a model
fabricating will contradict itself across samples — which makes them the only
option when there is nothing to check against.

An honest naming note. SelfCheckGPT samples one model repeatedly. RAGTruth
gives six *different* models answering the same prompt, so the consistency
detectors here are **cross-model**, not self-consistency. The mechanism is the
same (fabrications are idiosyncratic, facts are shared) and the implementation
is the paper's n-gram variant, but it is a different experiment and it carries
a different name everywhere it appears.

Three deliberately unflattering baselines are included — sentence position,
sentence length, and a constant. A detector that cannot beat "later sentences
are likelier fabricated" has not demonstrated anything about hallucination,
and on a corpus where models pad their endings that baseline is not weak.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_WORD = re.compile(r"[A-Za-z0-9']+")
_NUM = re.compile(r"\b\d[\d,./:-]*\b")
_CAP = re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")

# Words whose presence in a sentence says nothing about grounding.
_STOP = frozenset("""a an the and or but if while of to in on at by for with from as is are was
were be been being it its this that these those there here he she they we you i his her their our
your not no do does did has have had will would can could should may might must than then so such
which who whom whose what when where how also very more most other some any each""".split())


def _toks(t: str) -> list[str]:
    return _WORD.findall((t or "").lower())


def _content(t: str) -> list[str]:
    return [w for w in _toks(t) if w not in _STOP and len(w) > 2]


def _ngrams(toks: list[str], n: int) -> Counter:
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


# ------------------------------------------------------------ grounding

def novel_content_rate(sentence: str, context: str) -> float:
    """Fraction of content words absent from the context. The obvious baseline."""
    s = _content(sentence)
    if not s:
        return 0.0
    c = set(_content(context))
    return sum(1 for w in s if w not in c) / len(s)


def novel_bigram_rate(sentence: str, context: str) -> float:
    """Same idea at bigram level: catches recombination, not just new words.

    A model that fabricates by rearranging real entities ("Smith founded Acme"
    when the source says Acme hired Smith) leaves every unigram grounded and
    the bigrams novel.
    """
    s = _ngrams(_toks(sentence), 2)
    if not s:
        return 0.0
    c = _ngrams(_toks(context), 2)
    total = sum(s.values())
    return sum(v for g, v in s.items() if g not in c) / total


def ungrounded_numbers(sentence: str, context: str) -> float:
    """Numbers and dates in the sentence that do not appear in the context.

    Aimed squarely at RAGTruth's 'Evident Conflict' type, which is dominated
    by altered figures and dates. A number is the one token type where being
    absent from the source is nearly always an error rather than paraphrase.
    """
    nums = _NUM.findall(sentence or "")
    if not nums:
        return 0.0
    ctx = context or ""
    norm = lambda x: x.strip(".,:/-").replace(",", "")
    cnorm = {norm(x) for x in _NUM.findall(ctx)}
    return sum(1 for n in nums if norm(n) not in cnorm) / len(nums)


def ungrounded_entities(sentence: str, context: str) -> float:
    """Capitalised tokens absent from the context — a proxy for invented names.

    Aimed at 'Baseless Info'. Crude: it cannot tell a new entity from a
    sentence-initial common word, which is exactly why it is reported next to
    detectors that do not share that weakness rather than on its own.
    """
    caps = [w for w in _CAP.findall(sentence or "")]
    if not caps:
        return 0.0
    cl = (context or "").lower()
    return sum(1 for w in caps if w.lower() not in cl) / len(caps)


def max_context_overlap(sentence: str, context: str, window: int = 40) -> float:
    """1 - best local overlap with any context window. High = poorly supported.

    Whole-document overlap is easy to satisfy by accident on a long context;
    requiring the support to be *localised* is a stricter and more useful test.
    """
    s = set(_content(sentence))
    if not s:
        return 0.0
    ctoks = _content(context)
    if not ctoks:
        return 1.0
    best = 0.0
    step = max(1, window // 2)
    for i in range(0, max(1, len(ctoks) - window + 1), step):
        w = set(ctoks[i:i + window])
        best = max(best, len(s & w) / len(s))
        if best == 1.0:
            break
    return 1.0 - best


# ---------------------------------------------------- cross-model consistency

def crossmodel_ngram_score(sentence: str, other_responses: list[str],
                           n: int = 1) -> float:
    """SelfCheckGPT's n-gram variant, run across models instead of samples.

    Fit a simple n-gram language model on the other responses to the same
    prompt, then score the sentence by its average negative log-probability
    under that model. A sentence made of material the other models also
    produced is cheap to encode; a fabrication is expensive. Laplace
    smoothing keeps unseen tokens finite, and the returned value rises with
    hallucination so every detector in this module points the same way.
    """
    toks = _toks(sentence)
    if not toks:
        return 0.0
    pool: list[str] = []
    for r in other_responses:
        pool.extend(_toks(r))
    if not pool:
        return 0.0
    counts = Counter(_ngrams(pool, n)) if n > 1 else Counter(pool)
    vocab = len(counts) + 1
    total = sum(counts.values())
    units = list(_ngrams(toks, n)) if n > 1 else toks
    if not units:
        return 0.0
    logps = [math.log((counts.get(u, 0) + 1) / (total + vocab)) for u in units]
    return float(-sum(logps) / len(logps))


def crossmodel_content_disagreement(sentence: str, other_responses: list[str]) -> float:
    """Fraction of the sentence's content words no other model produced.

    The cheapest possible consistency signal, and included because if it
    matches the n-gram language-model variant then the extra machinery of the
    latter is not earning its place on this corpus.
    """
    s = _content(sentence)
    if not s:
        return 0.0
    pool = set()
    for r in other_responses:
        pool.update(_content(r))
    return sum(1 for w in s if w not in pool) / len(s)


# --------------------------------------------------------------- baselines

def position_in_response(index: int, n_sentences: int) -> float:
    """Relative position. Not a hallucination detector — a confound check."""
    return index / max(n_sentences - 1, 1)


def sentence_length(sentence: str) -> float:
    return float(len(_toks(sentence)))


# ------------------------------------------------------------- NLI backend

class NLIGroundingDetector:
    """Entailment-based grounding, for when a model is available.

    The strongest published grounding detectors ask an NLI model whether the
    context entails the sentence. That needs weights, so this class takes the
    same pluggable-backend approach the judge does: it is implemented and
    unit-tested against a stub here, and runs against a real cross-encoder
    (DeBERTa-MNLI or similar) wherever one can be loaded.

    `backend.entailment(premise, hypothesis) -> dict` must return probabilities
    keyed 'entailment' / 'neutral' / 'contradiction'.
    """

    name = "nli_grounding"

    def __init__(self, backend, window: int = 60, stride: int = 30,
                 max_windows: int = 12) -> None:
        self.backend = backend
        self.window = window
        self.stride = stride
        self.max_windows = max_windows

    def _windows(self, context: str) -> list[str]:
        toks = (context or "").split()
        if not toks:
            return []
        out = [" ".join(toks[i:i + self.window])
               for i in range(0, max(1, len(toks) - self.window + 1), self.stride)]
        return out[: self.max_windows]

    def __call__(self, sentence: str, context: str) -> float:
        """1 - max entailment over context windows. Higher = less grounded."""
        wins = self._windows(context)
        if not wins:
            return 1.0
        best = 0.0
        for w in wins:
            try:
                probs = self.backend.entailment(w, sentence)
            except Exception:
                continue
            best = max(best, float(probs.get("entailment", 0.0)))
            if best > 0.99:
                break
        return 1.0 - best


class StubNLIBackend:
    """Deterministic stand-in: lexical overlap dressed as entailment.

    Exists so the NLI code path is exercised by the test suite without model
    weights. It is NOT an NLI model and its scores are never reported as one.
    """

    name = "stub_nli"

    def entailment(self, premise: str, hypothesis: str) -> dict:
        h = set(_content(hypothesis))
        if not h:
            return {"entailment": 1.0, "neutral": 0.0, "contradiction": 0.0}
        p = set(_content(premise))
        cov = len(h & p) / len(h)
        return {"entailment": cov, "neutral": (1 - cov) * 0.7,
                "contradiction": (1 - cov) * 0.3}


# The registry the studies iterate over. Each entry says what it needs, so the
# report can state plainly which detectors had access to the source document
# and which did not — a comparison that ignores that is not a fair fight.
GROUNDING = {
    "grounding_novel_content": novel_content_rate,
    "grounding_novel_bigrams": novel_bigram_rate,
    "grounding_ungrounded_numbers": ungrounded_numbers,
    "grounding_ungrounded_entities": ungrounded_entities,
    "grounding_local_overlap": max_context_overlap,
}

CONSISTENCY = {
    "crossmodel_unigram_lm": lambda s, others: crossmodel_ngram_score(s, others, 1),
    "crossmodel_bigram_lm": lambda s, others: crossmodel_ngram_score(s, others, 2),
    "crossmodel_content_disagreement": crossmodel_content_disagreement,
}

BASELINES = ("baseline_position", "baseline_length")
