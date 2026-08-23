"""
judge.py — G-Eval, implemented rather than imported.

G-Eval (Liu et al., 2023) is three ideas stacked, and the third is the one
people skip:

  1. Give the model the evaluation *criteria* verbatim, not just "rate this".
  2. Give it explicit chain-of-thought evaluation *steps* before the score.
  3. Do not take the sampled token as the score. Read the probability
     distribution over the score tokens and return the expectation,
     sum_i p(i) * i.

Step 3 exists because a 1-5 integer scale is a very coarse instrument. Any
greedy decode collapses the model's actual uncertainty onto one integer, which
produces enormous numbers of ties, and ties destroy rank correlation — the
statistic the whole exercise is measured by. Probability weighting recovers a
continuous score from the same forward pass at no extra cost.

This implementation uses the prompt templates released by the G-Eval authors
(`prompts/geval/*.txt`), so the judge being validated here is the published
one, not a paraphrase of it. Where a backend cannot expose logprobs, the judge
degrades to parsing the generated integer and *records that it did so*, because
the two modes are not interchangeable and a report that mixes them silently is
comparing two different instruments.

Pairwise judging lives here too, with swap-averaging built in rather than
offered as an option: a pairwise verdict from a single presentation order is
known to be position-sensitive, so the default protocol is to ask twice.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from ..harness.registry import REGISTRY, ScorerResult

PROMPT_DIR = Path(__file__).resolve().parent.parent.parent / "prompts" / "geval"

# The G-Eval release names its prompt files by abbreviation.
DIMENSION_FILES = {
    "coherence": "coh_detailed.txt",
    "consistency": "con_detailed.txt",
    "fluency": "flu_detailed.txt",
    "relevance": "rel_detailed.txt",
}

# The score range each *prompt* asks for. Read from the published rubrics, not
# assumed — and note the mismatch this exposes: the G-Eval fluency prompt asks
# for 1-3 while SummEval's human fluency ratings are on 1-5 (verified: human
# fluency values span 1.0-5.0 in thirds). That is a property of the published
# setup, not a bug here, and it is harmless *only* because this study reports
# rank correlation, which is invariant to a monotone change of scale. It would
# quietly corrupt any absolute-error metric, which is one reason none is used.
# Putting probability mass on score tokens the rubric never defined would be a
# real error, so the token set follows the prompt.
DIMENSION_RANGE = {
    "coherence": (1, 5), "consistency": (1, 5),
    "fluency": (1, 3), "relevance": (1, 5),
}

_SCORE_RE = re.compile(r"-?\d+(?:\.\d+)?")


def load_template(dimension: str) -> str:
    path = PROMPT_DIR / DIMENSION_FILES[dimension]
    if not path.exists():
        raise FileNotFoundError(
            f"G-Eval prompt for '{dimension}' missing at {path}. "
            f"These are the published templates; see prompts/geval/PROVENANCE.md")
    return path.read_text()


def build_prompt(dimension: str, source: str, summary: str,
                 template: str | None = None) -> str:
    tpl = template if template is not None else load_template(dimension)
    return tpl.replace("{{Document}}", source or "").replace("{{Summary}}", summary or "")


@dataclass
class JudgeVerdict:
    score: float | None
    # "probability_weighted"          full distribution over the rubric range
    # "probability_weighted_partial"  backend exposed only some score tokens
    # "parsed"                        no logprobs; the generated integer
    # "failed"                        no usable score
    mode: str
    raw: str | None = None
    distribution: dict[str, float] | None = None
    error: str | None = None
    coverage: float | None = None


def probability_weighted_score(backend, prompt: str,
                               lo: int, hi: int) -> JudgeVerdict:
    """G-Eval step 3: expectation over the score tokens."""
    candidates = [str(i) for i in range(lo, hi + 1)]
    try:
        lps = backend.token_logprobs(prompt, candidates)
    except Exception as exc:
        lps = None
        parse_note = f"{type(exc).__name__}: {exc}"
    else:
        parse_note = None

    if lps:
        probs = {k: math.exp(v) for k, v in lps.items()}
        z = sum(probs.values())
        if z > 0:
            probs = {k: v / z for k, v in probs.items()}
            expectation = sum(int(k) * p for k, p in probs.items())
            # Coverage matters. Several API backends expose only a truncated
            # top-k, so a "distribution" can contain one score token — in which
            # case renormalising makes it a probability of 1.0 and the
            # "expectation" is just the mode with a continuous-looking label.
            # Stamping that as probability_weighted would silently pool two
            # different instruments, exactly what the mode field exists to stop.
            covered = len(probs)
            mode = ("probability_weighted" if covered == len(candidates)
                    else "probability_weighted_partial")
            return JudgeVerdict(expectation, mode,
                                distribution={k: round(v, 6) for k, v in probs.items()},
                                coverage=covered / len(candidates))

    # Fallback: greedy decode and parse. Coarser, and labelled as such.
    try:
        raw = backend.generate(prompt, max_tokens=8)
    except Exception as exc:
        return JudgeVerdict(None, "failed",
                            error=parse_note or f"{type(exc).__name__}: {exc}")
    # Take the LAST number, not the first: a chatty judge writes "1. Read the
    # article... Score: 4", and the first number is a list marker.
    nums = _SCORE_RE.findall(raw or "")
    m = nums[-1] if nums else None
    if not m:
        return JudgeVerdict(None, "failed", raw=raw,
                            error="no numeric score in judge output")
    val = float(m)
    if not (lo <= val <= hi):
        return JudgeVerdict(None, "failed", raw=raw,
                            error=f"score {val} outside rubric range [{lo},{hi}]")
    return JudgeVerdict(val, "parsed", raw=raw)


class GEvalJudge:
    """Pointwise G-Eval judge for one SummEval dimension."""

    def __init__(self, backend, dimension: str, template: str | None = None,
                 prompt_version: str = "geval-published") -> None:
        if dimension not in DIMENSION_FILES:
            raise KeyError(f"unknown dimension '{dimension}'")
        self.backend = backend
        self.dimension = dimension
        self.template = template if template is not None else load_template(dimension)
        self.lo, self.hi = DIMENSION_RANGE[dimension]
        self.prompt_version = prompt_version

    def __call__(self, item) -> ScorerResult:
        prompt = build_prompt(self.dimension, item.source, item.summary, self.template)
        v = probability_weighted_score(self.backend, prompt, self.lo, self.hi)
        if v.score is None:
            return ScorerResult(None, {"mode": v.mode, "raw": v.raw}, error=v.error)
        return ScorerResult(v.score, {
            "mode": v.mode,
            "coverage": v.coverage,
            "distribution": v.distribution,
            "prompt_version": self.prompt_version,
            "backend": getattr(self.backend, "name", "unknown"),
        })


PAIRWISE_TEMPLATE = """You are comparing two summaries of the same news article.

Evaluation criteria: {criteria}

Article:
{document}

Summary A:
{a}

Summary B:
{b}

Which summary is better on the stated criterion? Answer with exactly one \
character: A or B.
Answer:"""


@dataclass
class PairwiseVerdict:
    winner: str | None              # "A" | "B" | "tie" | None on failure
    order_1: str | None             # verdict with A presented first
    order_2: str | None             # verdict with the order swapped
    flipped: bool                   # the two presentations disagreed
    error: str | None = None


class PairwiseJudge:
    """Pairwise comparison with mandatory position swapping.

    A single-order pairwise verdict conflates "A is better" with "the model
    prefers whatever it read first". Asking both ways costs a second call and
    turns that confound into a measurement: `flipped` is per-comparison
    evidence of position sensitivity, and its rate across a corpus is the
    position-bias statistic reported in the bias study.
    """

    def __init__(self, backend, criteria: str = "overall quality") -> None:
        self.backend = backend
        self.criteria = criteria

    def _ask(self, document: str, a: str, b: str) -> str | None:
        prompt = PAIRWISE_TEMPLATE.format(criteria=self.criteria, document=document,
                                          a=a, b=b)
        try:
            lps = self.backend.token_logprobs(prompt, ["A", "B"])
        except Exception:
            lps = None
        if lps and len(lps) == 2:
            return "A" if lps["A"] >= lps["B"] else "B"
        try:
            raw = (self.backend.generate(prompt, max_tokens=4) or "").strip().upper()
        except Exception:
            return None
        for ch in raw:
            if ch in ("A", "B"):
                return ch
        return None

    def compare(self, document: str, a: str, b: str) -> PairwiseVerdict:
        first = self._ask(document, a, b)
        second = self._ask(document, b, a)          # swapped presentation
        if first is None or second is None:
            # order_2 is documented as "the swapped verdict, translated back
            # into A/B terms". On the error path there is nothing to translate,
            # so it stays None rather than carrying a raw verdict under a field
            # name that promises a translated one.
            return PairwiseVerdict(None, first, None, False,
                                   error="judge produced no parseable verdict")
        # Translate the swapped verdict back into A/B terms.
        second_in_ab = "B" if second == "A" else "A"
        flipped = first != second_in_ab
        winner = "tie" if flipped else first
        return PairwiseVerdict(winner, first, second_in_ab, flipped)


def register_pointwise(backend, registry=REGISTRY, prefix: str = "judge_geval",
                       dimensions=tuple(DIMENSION_FILES)) -> list[str]:
    names = []
    for d in dimensions:
        n = f"{prefix}_{d}"
        registry.add(n, "judge", GEvalJudge(backend, d), dimension=d,
                     cost_per_item=1.0,
                     version=f"{getattr(backend, 'name', 'unknown')}/geval-published")
        names.append(n)
    return names
