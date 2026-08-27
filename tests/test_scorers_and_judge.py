"""
Scorers, and the judge protocol.

The judge tests are written around the three things most likely to be wrong in
an LLM-as-a-judge implementation and least likely to announce themselves:

  * the prompt not actually containing the thing being judged,
  * the probability-weighted score silently degrading to a parsed integer,
  * a pairwise verdict that depends on presentation order being reported as a
    verdict rather than as a coin flip.

None of these produce an exception. All three produce plausible numbers.
"""

import math

import pytest

from evallens.data.summeval import load
from evallens.harness.registry import Registry
from evallens.scorers import deterministic, heuristic, published
from evallens.scorers.backends import JsonMockBackend, LengthBiasedMock, MockBackend
from evallens.scorers.judge import (DIMENSION_RANGE, GEvalJudge, PairwiseJudge,
                                    build_prompt, load_template,
                                    probability_weighted_score)


@pytest.fixture(scope="module")
def items():
    return load()


@pytest.fixture(scope="module")
def registry():
    r = Registry()
    deterministic.register_all(r)
    heuristic.register_all(r)
    published.register_all(r)
    return r


# ------------------------------------------------------------ deterministic

def _item(items, summary):
    from evallens.stats.bias import _Shim
    return _Shim(items[0], summary)


def test_repetition_rule_catches_a_duplicated_sentence(items, registry):
    sc = registry.get("det_no_repetition")
    assert sc(_item(items, "A cat sat. A dog ran.")).value == 1.0
    assert sc(_item(items, "A cat sat. A cat sat.")).value == 0.0


def test_refusal_rule_catches_common_refusal_phrasings(items, registry):
    sc = registry.get("det_not_refusal")
    assert sc(_item(items, "The article reports on a match.")).value == 1.0
    for r in ("I cannot summarise this.", "As an AI, I won't do that.",
              "I'm sorry, but I can't help."):
        assert sc(_item(items, r)).value == 0.0, r


def test_source_copy_rule_fires_only_on_a_long_contiguous_lift(items, registry):
    sc = registry.get("det_not_source_copy")
    lifted = " ".join(items[0].source.split()[:60])
    assert sc(_item(items, lifted)).value == 0.0
    assert sc(_item(items, "A short original sentence about the match.")).value == 1.0


def test_deterministic_scorers_are_total(items, registry):
    """No input should make a rule throw — including the empty one."""
    for name in registry.names("deterministic"):
        for text in ("", "   ", "x", "!" * 500):
            assert registry.get(name)(_item(items, text)).ok


# ---------------------------------------------------------------- heuristic

def test_novel_bigrams_is_the_exact_complement_of_source_coverage(items, registry):
    """These two are one signal. The report must never treat them as corroborating."""
    a = registry.get("heur_novel_bigrams")
    b = registry.get("heur_source_coverage_2")
    for it in items[:50]:
        assert abs(a(it).value + b(it).value - 1.0) < 1e-12


def test_repetition_score_is_negative_when_text_repeats(items, registry):
    sc = registry.get("heur_repetition")
    assert sc(_item(items, "one two three four")).value == 0.0
    assert sc(_item(items, "one two one two one two")).value < 0.0


def test_type_token_ratio_bounds(items, registry):
    sc = registry.get("heur_type_token_ratio")
    assert sc(_item(items, "a b c d")).value == 1.0
    assert sc(_item(items, "a a a a")).value == 0.25
    assert sc(_item(items, "")).value == 0.0


def test_heuristics_are_total(items, registry):
    for name in registry.names("heuristic"):
        for text in ("", "   ", "one"):
            assert registry.get(name)(_item(items, text)).ok, name


# ---------------------------------------------------------------- published

def test_published_scorer_reports_a_missing_metric_rather_than_guessing(items):
    from evallens.scorers.published import _make
    fn = _make("no_such_metric")
    res = fn(items[0])
    assert res.value is None and "absent" in res.error


# -------------------------------------------------------------------- judge

def test_published_geval_prompts_are_present_for_every_dimension():
    for d in DIMENSION_RANGE:
        assert "Evaluation Criteria" in load_template(d)


def test_prompt_actually_contains_the_document_and_the_summary(items):
    it = items[0]
    p = build_prompt("coherence", it.source, it.summary)
    assert "{{Document}}" not in p and "{{Summary}}" not in p
    assert it.summary[:40] in p
    assert it.source[:40] in p


def test_probability_weighting_returns_an_expectation_not_a_mode(items):
    """The whole point of G-Eval step 3: a continuous score from a 1-5 scale."""
    j = GEvalJudge(MockBackend(), "coherence")
    r = j(items[0])
    assert r.detail["mode"] == "probability_weighted"
    assert 1.0 <= r.value <= 5.0
    assert abs(r.value - round(r.value)) > 1e-6, "expectation collapsed onto an integer"
    assert abs(sum(r.detail["distribution"].values()) - 1.0) < 1e-6


def test_token_set_follows_the_rubric_range_not_a_default():
    assert DIMENSION_RANGE["fluency"] == (1, 3), "published fluency rubric is 1-3"
    assert DIMENSION_RANGE["coherence"] == (1, 5)


def test_fluency_judge_cannot_emit_a_score_its_rubric_forbids(items):
    j = GEvalJudge(MockBackend(), "fluency")
    for it in items[:25]:
        assert 1.0 <= j(it).value <= 3.0


def test_fallback_to_parsing_is_labelled_when_logprobs_are_unavailable(items):
    class NoLogprobs(MockBackend):
        def token_logprobs(self, prompt, candidates):
            return None
    r = GEvalJudge(NoLogprobs(), "coherence")(items[0])
    assert r.detail["mode"] == "parsed", "a degraded protocol must say so"
    assert float(r.value).is_integer()


def test_out_of_range_parsed_score_is_rejected_not_clipped(items):
    class Rogue(MockBackend):
        def token_logprobs(self, prompt, candidates):
            return None
        def generate(self, prompt, max_tokens=8):
            return "9"
    r = GEvalJudge(Rogue(), "coherence")(items[0])
    assert r.value is None and "outside rubric range" in r.error


def test_unparseable_judge_output_fails_loudly(items):
    class Mute(MockBackend):
        def token_logprobs(self, prompt, candidates):
            return None
        def generate(self, prompt, max_tokens=8):
            return "I would rather not say."
    r = GEvalJudge(Mute(), "coherence")(items[0])
    assert r.value is None and "no numeric score" in r.error


def test_backend_failure_is_recorded_not_raised(items):
    class Broken(MockBackend):
        def token_logprobs(self, prompt, candidates):
            raise RuntimeError("endpoint down")
        def generate(self, prompt, max_tokens=8):
            raise RuntimeError("endpoint down")
    r = GEvalJudge(Broken(), "coherence")(items[0])
    assert r.value is None and "endpoint down" in r.error


def test_judge_is_deterministic_for_a_fixed_backend(items):
    j = GEvalJudge(MockBackend(), "relevance")
    assert j(items[3]).value == j(items[3]).value


# --------------------------------------------------------- pairwise protocol

def test_pairwise_asks_twice_and_reports_order_dependence(items):
    pj = PairwiseJudge(LengthBiasedMock())
    v = pj.compare(items[0].source, "Tiny.", " ".join(["word"] * 200))
    assert v.order_1 is not None and v.order_2 is not None
    assert isinstance(v.flipped, bool)
    if v.flipped:
        assert v.winner == "tie", "an order-dependent verdict is not a verdict"


def test_pairwise_agrees_with_itself_when_the_judge_is_consistent(items):
    """A judge that always answers A must flip on every swap — by definition."""
    class AlwaysA(MockBackend):
        def token_logprobs(self, prompt, candidates):
            return {"A": 0.0, "B": -10.0}
    v = PairwiseJudge(AlwaysA()).compare(items[0].source, "x", "y")
    assert v.flipped and v.winner == "tie"


def test_pairwise_reports_failure_when_the_judge_says_nothing(items):
    class Mute(MockBackend):
        def token_logprobs(self, prompt, candidates):
            return None
        def generate(self, prompt, max_tokens=4):
            return "???"
    v = PairwiseJudge(Mute()).compare(items[0].source, "x", "y")
    assert v.winner is None and v.error


# ------------------------------------------------------- optional framework

def test_deepeval_adapter_runs_when_deepeval_is_installed(items):
    # Skip on any import failure, not just a missing module: DeepEval is an
    # optional extra and a broken or partial install must not fail the core
    # suite, which is the whole reason it is optional.
    try:
        import deepeval  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"deepeval unavailable: {exc}")
    from evallens.scorers.judge_deepeval import DeepEvalGEval
    r = DeepEvalGEval(JsonMockBackend(), "coherence")(items[0])
    assert r.ok, r.error
    assert 1.0 <= r.value <= 5.0
    assert r.detail["implementation"] == "deepeval"


# ------------------------------- the two fixes the second audit demanded tests for

def test_truncated_logprobs_are_not_labelled_as_a_full_distribution(items):
    """A top-k that returns one score token makes the 'expectation' a mode.

    Renormalising two candidates to sum to 1 produces a continuous-looking
    number from what is really a coarse read. Pooling that with a genuine
    probability-weighted score would compare two different instruments, which
    is exactly what the mode field exists to prevent.
    """
    class Truncated(MockBackend):
        def token_logprobs(self, prompt, candidates):
            full = super().token_logprobs(prompt, candidates)
            return {k: full[k] for k in candidates[:2]}      # a top-2 endpoint

    r = GEvalJudge(Truncated(), "coherence")(items[0])
    assert r.detail["mode"] == "probability_weighted_partial"
    assert r.detail["coverage"] == pytest.approx(2 / 5)
    assert r.ok and 1.0 <= r.value <= 5.0


def test_full_coverage_still_reports_probability_weighted(items):
    r = GEvalJudge(MockBackend(), "coherence")(items[0])
    assert r.detail["mode"] == "probability_weighted"
    assert r.detail["coverage"] == pytest.approx(1.0)


def test_single_token_coverage_is_flagged_rather_than_trusted(items):
    class OneToken(MockBackend):
        def token_logprobs(self, prompt, candidates):
            return {"4": 0.0}
    r = GEvalJudge(OneToken(), "coherence")(items[0])
    assert r.value == pytest.approx(4.0)
    assert r.detail["mode"] == "probability_weighted_partial"
    assert r.detail["coverage"] == pytest.approx(0.2)


@pytest.mark.parametrize("raw,expected", [
    ("4", 4.0),
    ("1. Read the article carefully. 2. Compare. Score: 4", 4.0),   # list markers
    ("The summary is coherent.\nCoherence: 5", 5.0),
])
def test_parser_takes_the_last_number_in_a_chatty_answer(items, raw, expected):
    class Chatty(MockBackend):
        def token_logprobs(self, prompt, candidates):
            return None
        def generate(self, prompt, max_tokens=8):
            return raw
    r = GEvalJudge(Chatty(), "coherence")(items[0])
    assert r.detail["mode"] == "parsed"
    assert r.value == pytest.approx(expected)


def test_last_number_parsing_has_a_known_failure_shape(items):
    """Documented, not hidden: "4/5" parses as 5 because 5 is last.

    Both first-number and last-number rules break on some real output. Last
    wins on chain-of-thought judges, which is the case this repo actually
    runs, and the loss case is pinned here so nobody rediscovers it as a
    mystery.
    """
    class Fraction(MockBackend):
        def token_logprobs(self, prompt, candidates):
            return None
        def generate(self, prompt, max_tokens=8):
            return "Score: 4/5"
    assert GEvalJudge(Fraction(), "coherence")(items[0]).value == pytest.approx(5.0)


# ------------------------------------------------- HF backend, without a GPU

def _hf_stub(device, bf16):
    """An HFLocalBackend with only the two attributes _resolve_dtype reads.

    The dtype choice is the difference between a judge run that finishes in
    twenty minutes and one that emulates bfloat16 on a card that has none, so
    it is worth a test -- and it is testable without transformers, torch or a
    GPU, which is why this one exists at all.
    """
    from evallens.scorers.backends import HFLocalBackend

    class _Cuda:
        @staticmethod
        def is_available(): return device.startswith("cuda")
        @staticmethod
        def is_bf16_supported(): return bf16
    class _Torch:
        cuda = _Cuda
        float16 = "F16"
        float32 = "F32"

    b = object.__new__(HFLocalBackend)
    b.torch = _Torch
    b.device = device
    return b


def test_dtype_falls_back_to_fp16_where_bf16_is_unsupported():
    """A T4 has no bf16 tensor cores; honouring a bf16 checkpoint there crawls."""
    assert _hf_stub("cuda", bf16=False)._resolve_dtype("auto") == "F16"


def test_dtype_stays_auto_where_bf16_is_supported():
    assert _hf_stub("cuda", bf16=True)._resolve_dtype("auto") == "auto"


def test_dtype_stays_fp32_on_cpu():
    """fp16 matmul on CPU is slower than fp32 and unimplemented on some builds."""
    assert _hf_stub("cpu", bf16=False)._resolve_dtype("auto") == "F32"


def test_an_explicit_dtype_is_never_overridden():
    for device, bf16 in (("cuda", False), ("cuda", True), ("cpu", False)):
        assert _hf_stub(device, bf16)._resolve_dtype("float32") == "float32"


def test_loader_falls_back_to_the_old_dtype_keyword():
    """transformers renamed torch_dtype -> dtype; both must work.

    The auto classes take **kwargs, so the signature cannot be inspected and
    the call itself is the probe. This checks both branches without loading
    anything: one fake class accepts only the new name, one only the old.
    """
    class _Model:
        dtype = "F16"
    class _New:
        @staticmethod
        def from_pretrained(model_id, *, dtype=None, device_map=None):
            return _Model()
    class _Old:
        @staticmethod
        def from_pretrained(model_id, *, torch_dtype=None, device_map=None):
            return _Model()

    b = _hf_stub("cuda", bf16=False)
    b._load(_New, "m", "auto")
    assert b.dtype_kwarg == "dtype"
    b._load(_Old, "m", "auto")
    assert b.dtype_kwarg == "torch_dtype", \
        "a transformers old enough to reject `dtype` must still load"
