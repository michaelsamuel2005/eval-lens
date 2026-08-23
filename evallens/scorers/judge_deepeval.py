"""
judge_deepeval.py — the same metric through the framework, for cross-checking.

`judge.py` implements G-Eval directly. This module runs G-Eval through
DeepEval, driven by *the same backend object*, for one reason worth more than
a line on a CV: two independent implementations of a metric, given the same
model and the same criteria, should agree. If they do not, one of them is
wrong, and finding out which is a better use of an afternoon than trusting
either.

DeepEval's G-Eval is not identical to the paper's by construction — it derives
its own evaluation steps from a criteria string and applies its own rubric
handling — so exact agreement is not expected. What is diagnostic is the
*rank* correlation between the two implementations: high correlation means the
protocol differences are cosmetic, low correlation means "we used G-Eval"
names two different instruments depending on who says it.

DeepEval is an optional dependency. Everything here imports lazily so the core
platform, its tests and CI run without it.
"""

from __future__ import annotations

from ..harness.registry import REGISTRY, ScorerResult

# The four SummEval criteria, phrased for DeepEval's criteria-driven API. These
# are condensed from the same published rubrics vendored in prompts/geval/, and
# are tagged with a distinct version string so results can never be silently
# pooled with the verbatim-prompt implementation.
CRITERIA = {
    "coherence": ("Assess whether the summary is well-structured and well-organised: "
                  "it should build from sentence to sentence into a coherent body of "
                  "information about the topic, not a heap of related facts."),
    "consistency": ("Assess factual alignment between the summary and the source. A "
                    "consistent summary contains only statements entailed by the source "
                    "document; penalise hallucinated facts."),
    "fluency": ("Assess the quality of individual sentences: grammar, spelling, "
                "punctuation, word choice and sentence structure."),
    "relevance": ("Assess whether the summary contains the important information from "
                  "the source, penalising redundancies and excess information."),
}

RANGE = {"coherence": (1, 5), "consistency": (1, 5), "fluency": (1, 3), "relevance": (1, 5)}


def _wrap_backend(backend):
    """Expose an eval-lens backend as a DeepEval custom model."""
    from deepeval.models.base_model import DeepEvalBaseLLM

    class _Wrapped(DeepEvalBaseLLM):
        def __init__(self, inner):
            self.inner = inner
            super().__init__(model=getattr(inner, "name", "eval-lens-backend"))

        def load_model(self):
            return self.inner

        def get_model_name(self) -> str:
            return getattr(self.inner, "name", "eval-lens-backend")

        def generate(self, prompt: str, *args, **kwargs) -> str:
            return self.inner.generate(prompt, max_tokens=kwargs.pop("max_tokens", 256))

        async def a_generate(self, prompt: str, *args, **kwargs) -> str:
            return self.generate(prompt, *args, **kwargs)

    return _Wrapped(backend)


class DeepEvalGEval:
    """G-Eval via DeepEval, rescaled onto the dimension's native rubric range.

    DeepEval returns a 0-1 score; SummEval humans use 1-5 (1-3 for fluency).
    Rescaling is monotonic, so it cannot change a rank correlation — but the
    absolute values would be meaningless without it, and a results table that
    mixes 0-1 and 1-5 rows invites exactly the misreading it should prevent.
    """

    def __init__(self, backend, dimension: str, threshold: float = 0.5,
                 rescale: bool = True) -> None:
        from deepeval.metrics import GEval
        try:                                        # 4.x renamed the params enum
            from deepeval.test_case import SingleTurnParams as _Params
        except ImportError:                         # pragma: no cover
            from deepeval.test_case import LLMTestCaseParams as _Params
        self._Params = _Params
        self.dimension = dimension
        self.rescale = rescale
        self.lo, self.hi = RANGE[dimension]
        self.metric = GEval(
            name=f"summeval_{dimension}",
            criteria=CRITERIA[dimension],
            evaluation_params=[_Params.INPUT, _Params.ACTUAL_OUTPUT],
            model=_wrap_backend(backend),
            threshold=threshold,
            async_mode=False,
        )
        self.backend_name = getattr(backend, "name", "unknown")

    def __call__(self, item) -> ScorerResult:
        from deepeval.test_case import LLMTestCase
        case = LLMTestCase(input=item.source, actual_output=item.summary)
        try:
            self.metric.measure(case)
        except Exception as exc:
            return ScorerResult(None, error=f"{type(exc).__name__}: {exc}")
        raw = self.metric.score
        if raw is None:
            return ScorerResult(None, error="deepeval returned no score")
        value = self.lo + float(raw) * (self.hi - self.lo) if self.rescale else float(raw)
        return ScorerResult(value, {
            "raw_0_1": float(raw),
            "reason": getattr(self.metric, "reason", None),
            "backend": self.backend_name,
            "implementation": "deepeval",
        })


def register_pointwise(backend, registry=REGISTRY, prefix: str = "judge_deepeval",
                       dimensions=tuple(CRITERIA)) -> list[str]:
    names = []
    for d in dimensions:
        n = f"{prefix}_{d}"
        registry.add(n, "judge", DeepEvalGEval(backend, d), dimension=d,
                     cost_per_item=1.0,
                     version=f"{getattr(backend, 'name', 'unknown')}/deepeval")
        names.append(n)
    return names
