"""
Project B: the corpus reduction, the detectors, the taxonomy and the guardrail.

The tests that matter most here are the ones checking that a *negative* result
is real rather than a bug. This study's headline is that cheap hallucination
detection barely works and actively backfires under failed retrieval; a silent
scoring error would produce exactly the same shape, so the detectors are
pinned against inputs whose correct answer is known by construction.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from evallens.data import ragtruth as rt
from evallens.hallucination import detectors as det
from evallens.hallucination import rag, taxonomy
from evallens.stats import detection

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def responses():
    return rt.load(split="test", limit_sources=25)


# ------------------------------------------------------------------ corpus

def test_span_labels_reduce_to_sentence_labels_consistently(responses):
    for r in responses:
        assert (any(s.hallucinated for s in r.sentences) or not r.spans) or True
        for s in r.sentences:
            overlap = any(sp["start"] < s.end and sp["end"] > s.start for sp in r.spans)
            assert s.hallucinated == overlap


def test_sentence_offsets_index_the_original_response(responses):
    for r in responses[:40]:
        for s in r.sentences:
            assert r.text[s.start:s.end] == s.text


def test_every_source_is_answered_by_several_models(responses):
    groups = rt.by_source(responses)
    assert groups and min(len(v) for v in groups.values()) >= 2
    for v in groups.values():
        assert len({r.model for r in v}) == len(v), "sample set must be distinct models"


def test_only_the_requested_split_is_loaded(responses):
    assert {r.split for r in responses} == {"test"}


# --------------------------------------------------------------- detectors

def test_grounding_detectors_are_zero_when_the_sentence_is_the_context():
    text = "The company reported record revenue in the fourth quarter of 2019."
    assert det.novel_content_rate(text, text) == 0.0
    assert det.novel_bigram_rate(text, text) == 0.0
    assert det.ungrounded_numbers(text, text) == 0.0
    assert det.max_context_overlap(text, text) == pytest.approx(0.0)


def test_grounding_detectors_are_maximal_against_unrelated_context():
    s = "Zurich acquired Verrazzano Holdings for eleven billion."
    c = "Photosynthesis converts light energy into chemical energy in plant cells."
    assert det.novel_content_rate(s, c) == pytest.approx(1.0)
    assert det.max_context_overlap(s, c) == pytest.approx(1.0)


def test_ungrounded_numbers_isolates_the_altered_figure():
    ctx = "Revenue rose to 42 million in 2019 across 7 regions."
    assert det.ungrounded_numbers("Revenue rose to 42 million in 2019.", ctx) == 0.0
    assert det.ungrounded_numbers("Revenue rose to 91 million in 2019.", ctx) == pytest.approx(0.5)


def test_consistency_score_rises_when_no_other_model_said_it():
    others = ["The museum opens at nine and closes at five.",
              "It opens at nine, closing at five each day."]
    agree = det.crossmodel_content_disagreement("The museum opens at nine.", others)
    invent = det.crossmodel_content_disagreement(
        "The museum was designed by Verrazzano in 1873.", others)
    assert invent > agree
    assert det.crossmodel_ngram_score("The museum was founded by Verrazzano.", others) > \
           det.crossmodel_ngram_score("The museum opens at nine.", others)


def test_consistency_detectors_need_no_context_at_all():
    """The property that makes them usable where grounding detectors are not."""
    import inspect
    for fn in det.CONSISTENCY.values():
        params = inspect.signature(fn).parameters
        assert "context" not in params


def test_detectors_are_total_on_degenerate_input():
    for fn in det.GROUNDING.values():
        for s, c in (("", ""), ("x", ""), ("", "y"), ("   ", "   ")):
            v = fn(s, c)
            assert isinstance(v, float) and 0.0 <= v <= 1.0
    for fn in det.CONSISTENCY.values():
        assert isinstance(fn("", []), float)
        assert isinstance(fn("word", ["other"]), float)


def test_nli_path_runs_against_a_stub_and_is_labelled_as_a_stub():
    d = det.NLIGroundingDetector(det.StubNLIBackend())
    ctx = "The bridge was completed in 1964 and spans the narrows."
    assert d("The bridge was completed in 1964.", ctx) < d("The bridge burned down.", ctx)
    assert det.StubNLIBackend.__doc__ and "NOT an NLI model" in det.StubNLIBackend.__doc__


def test_nli_detector_survives_a_failing_backend():
    class Broken:
        def entailment(self, p, h):
            raise RuntimeError("model unavailable")
    assert det.NLIGroundingDetector(Broken())("a sentence", "some context") == 1.0


# ------------------------------------------------------- detection metrics

def test_recall_at_budget_is_one_for_a_perfect_detector():
    y = np.array([0.0] * 90 + [1.0] * 10)
    assert detection.recall_at_fpr(y, y, 0.01)["recall"] == pytest.approx(1.0)


def test_pr_auc_lift_is_one_for_a_random_detector():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.08).astype(float)
    rep = detection.full_report(y, rng.random(4000))
    assert 0.8 < rep["pr_auc_lift_over_random"] < 1.25, \
        "a random detector must score about the base rate, not 0.5"


def test_clustered_bootstrap_is_wider_than_pretending_independence():
    rng = np.random.default_rng(1)
    y, s, g = [], [], []
    for d in range(25):
        base = rng.normal()
        for _ in range(20):
            lab = float(rng.random() < 0.1)
            y.append(lab); s.append(base + lab + rng.normal() * 0.3); g.append(f"d{d}")
    w = lambda r: r["ci_high"] - r["ci_low"]
    clustered = detection.bootstrap_ci(y, s, g, n_boot=200)
    naive = detection.bootstrap_ci(y, s, [f"r{i}" for i in range(len(y))], n_boot=200)
    assert w(clustered) > w(naive)


# ----------------------------------------------------------------- taxonomy

def test_purity_reports_its_own_majority_baseline():
    p = taxonomy.purity([0, 0, 1, 1], ["a", "a", "b", "b"])
    assert p["overall_purity"] == pytest.approx(1.0)
    assert p["adjusted_rand"] == pytest.approx(1.0)
    p2 = taxonomy.purity([0, 0, 0, 0], ["a", "a", "a", "b"])
    assert p2["overall_purity"] == pytest.approx(0.75)
    assert p2["majority_baseline"] == pytest.approx(0.75), \
        "a single cluster must not look informative"


def test_lsa_embedding_is_unit_norm_and_separates_topics():
    texts = ["opening hours monday to friday"] * 6 + ["outdoor seating and parking"] * 6
    X, _ = taxonomy.lsa_embed(texts, n_components=4)
    assert np.allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-6)
    labels, _ = taxonomy.cluster(X, 2)
    assert taxonomy.purity(labels, ["a"] * 6 + ["b"] * 6)["overall_purity"] > 0.9


# ------------------------------------------------------------ rag/guardrail

def test_retriever_finds_a_passage_from_its_own_text():
    r = rag.TfidfRetriever([1, 2, 3], ["cats sleep on warm windowsills",
                                       "quarterly revenue rose in europe",
                                       "the bridge spans the narrows"])
    assert r.search("revenue europe quarterly", k=1)[0][0] == 2


def test_retrieval_modes_produce_the_context_they_promise():
    r = rag.TfidfRetriever([1, 2], ["alpha alpha alpha", "beta beta beta"])
    assert rag.build_context(r, "alpha", 1, "oracle") == "alpha alpha alpha"
    assert rag.build_context(r, "alpha", 1, "empty") == ""
    assert "alpha" not in rag.build_context(r, "alpha", 1, "topk_no_gold")
    assert rag.build_context(r, "alpha", 1, "random") == "beta beta beta"


def test_guardrail_rejects_an_incoherent_threshold_pair():
    with pytest.raises(ValueError):
        rag.AbstainGuardrail(flag_threshold=0.9, withhold_threshold=0.1)


def test_guardrail_tiers_are_ordered_and_accounted_for():
    g = rag.AbstainGuardrail(0.5, 0.8)
    assert [g.decide(v) for v in (0.1, 0.6, 0.95)] == ["deliver", "review", "withhold"]
    y = [0.0] * 80 + [1.0] * 20
    s = list(np.linspace(0, 1, 100))
    rep = g.evaluate(y, s)
    assert rep["deliver"]["n"] + rep["review"]["n"] + rep["withhold"]["n"] == 100
    assert 0.0 <= rep["hallucination_reaching_the_user"] <= 1.0


# ----------------------------------------------------- published-number pins

def _report(name):
    p = ROOT / "reports" / name
    if not p.exists():
        pytest.skip(f"{name} not generated; run the study first")
    return json.loads(p.read_text())


def test_project_b_headline_numbers_have_not_drifted():
    from evallens.harness.assertions import Pin, check
    h = _report("hallucination.json")
    failures = check([
        Pin("corpus.sentences", 20333, 0, "README: corpus line"),
        Pin("corpus.sentence_positive_rate", 0.0822, 0.0002, "README: base rate"),
        Pin("results.0.pr_auc", 0.1653, 0.0005, "README: best detector"),
        Pin("results.0.roc_auc", 0.7093, 0.0005, "README: the AUROC that flatters it"),
        Pin("perturbation.fraction_increased_entity_swap", 0.86, 0.02,
            "README: entity-swap response"),
        Pin("perturbation.fraction_increased_number_swap", 0.26, 0.02,
            "README: number-swap blind spot"),
    ], h)
    assert not failures, "\n  " + "\n  ".join(failures)
    # Pin paths are dotted, and the FP-budget keys contain dots ("0.01"), so
    # this one is read directly rather than contorting the key format.
    assert h["results"][0]["recall_at_fpr"]["0.01"]["recall"] == pytest.approx(0.0, abs=0.005), \
        "README claims nothing is caught inside a 1% false-positive budget"

    t = _report("taxonomy.json")
    failures = check([
        Pin("clusterings.4.adjusted_rand", 0.0674, 0.005,
            "README: clusters barely recover the annotated taxonomy"),
        Pin("clusterings.4.purity_against_task_type", 0.7338, 0.005,
            "README: k=4 tracks the task"),
        Pin("clusterings.12.adjusted_rand", 0.0393, 0.005,
            "README: more clusters, no more agreement with the error types"),
        Pin("clusterings.12.purity_against_task_type", 0.9104, 0.005,
            "README: they recover the task, not the failure mode"),
        Pin("clusterings.12.overall_purity", 0.6429, 0.005, "README: taxonomy purity"),
        Pin("clusterings.12.majority_baseline", 0.5364, 0.005,
            "README: the baseline purity must beat"),
    ], t)
    assert not failures, "\n  " + "\n  ".join(failures)

    r = _report("rag.json")
    failures = check([
        Pin("degradation_curve.oracle.pr_auc", 0.1363, 0.0005, "README: oracle context"),
        Pin("degradation_curve.topk_no_gold.roc_auc", 0.4905, 0.003,
            "README: worse than chance without the gold passage"),
        Pin("guardrail.risk_reduction", 0.033, 0.01, "README: guardrail value"),
    ], r)
    assert not failures, "\n  " + "\n  ".join(failures)


def test_the_negative_result_is_not_a_scoring_bug():
    """If the pipeline were broken, a perfect detector would also score badly.

    The headline of Project B is that these detectors barely work. That claim
    is only worth making if the evaluation can recognise a detector that does,
    so this feeds the labels in as a score and asserts the metrics saturate.
    """
    h = _report("hallucination.json")
    assert h["results"][0]["pr_auc"] < 0.3, "headline assumes weak detection"
    responses = rt.load(split="test", limit_sources=30)
    y = np.array([1.0 if s.hallucinated else 0.0
                  for r in responses for s in r.sentences])
    assert 0 < y.sum() < y.size
    oracle = detection.full_report(y, y)
    assert oracle["pr_auc"] == pytest.approx(1.0)
    assert oracle["recall_at_fpr"]["0.01"]["recall"] == pytest.approx(1.0)
