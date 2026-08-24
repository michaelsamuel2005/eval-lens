"""
Corpus provenance, the scorer registry, telemetry and the drift pins.

The provenance tests matter more than they look. This study's headline numbers
depend on 6,400 human ratings being what two independent research groups both
say they are; if that ever stops being true, every correlation in the report
is measuring something else and should fail loudly rather than shift quietly.
"""

import json
import math
from pathlib import Path

import pytest

from evallens.data.summeval import DIMENSIONS, load, summary, verify_provenance
from evallens.harness.registry import Registry, ScorerResult
from evallens.harness.telemetry import Record, TelemetryWriter, content_hash, read

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------- provenance

def test_two_independent_copies_of_the_annotations_agree_exactly():
    p = verify_provenance()
    assert p["items_absent_from_bartscore"] == 0
    assert p["human_scores_cross_checked"] == 6400
    assert p["human_scores_identical"] == p["human_scores_cross_checked"]
    assert p["max_absolute_disagreement"] == 0.0


def test_corpus_shape_is_the_published_summeval():
    s = summary()
    assert s["items"] == 1600
    assert s["documents"] == 100
    assert s["systems"] == 16
    assert s["items_with_published_metrics"] == 1600


def test_every_item_has_all_four_dimensions_in_range():
    for it in load():
        assert set(it.human) == set(DIMENSIONS)
        for d in DIMENSIONS:
            assert 1.0 <= it.human[d] <= 5.0


def test_strict_load_would_refuse_a_conflicting_merge(monkeypatch):
    """The provenance guard must actually be able to fire."""
    from evallens.data import summeval as mod
    real = mod._load_bartscore()
    doc = next(iter(real))
    sysid = next(iter(real[doc]["sys_summs"]))
    real[doc]["sys_summs"][sysid]["scores"]["coherence"] = 99.0
    monkeypatch.setattr(mod, "_load_bartscore", lambda: real)
    with pytest.raises(ValueError, match="conflicts"):
        mod.load(strict=True)


# ----------------------------------------------------------------- registry

def test_registry_rejects_duplicate_names():
    r = Registry()
    r.add("a", "heuristic", lambda i: ScorerResult(1.0))
    with pytest.raises(ValueError, match="already registered"):
        r.add("a", "heuristic", lambda i: ScorerResult(2.0))


def test_registry_rejects_unknown_family():
    r = Registry()
    with pytest.raises(ValueError, match="unknown family"):
        r.add("a", "vibes", lambda i: ScorerResult(1.0))


def test_a_raising_scorer_is_captured_not_propagated():
    r = Registry()
    s = r.add("boom", "heuristic", lambda i: 1 / 0)
    res = s(None)
    assert res.value is None and not res.ok
    assert "ZeroDivisionError" in res.error


def test_bare_float_return_is_coerced():
    r = Registry()
    s = r.add("plain", "heuristic", lambda i: 3)
    assert s(None).value == 3.0


# ---------------------------------------------------------------- telemetry

def test_content_hash_is_stable_and_order_sensitive():
    assert content_hash("a", "b") == content_hash("a", "b")
    assert content_hash("a", "b") != content_hash("b", "a")
    # Field boundaries must not be forgeable by concatenation.
    assert content_hash("ab", "") != content_hash("a", "b")


def test_telemetry_roundtrip(tmp_path):
    p = tmp_path / "t.jsonl"
    with TelemetryWriter(p, "run1", buffer=2) as tw:
        for i in range(5):
            tw.write(Record("run1", f"d{i}", "M1", "h", "sc", "heuristic", "1",
                            None, float(i), None, 1.0))
    rows = read(p)
    assert len(rows) == 5 and rows[0]["run_id"] == "run1"
    assert [r["value"] for r in rows] == [0.0, 1.0, 2.0, 3.0, 4.0]


# --------------------------------------------------------------- drift pins

def _report(name):
    p = ROOT / "reports" / name
    if not p.exists():
        pytest.skip(f"{name} not generated; run the study first")
    return json.loads(p.read_text())


def test_published_correlations_have_not_drifted():
    """Every headline number in the README, pinned to the code that made it.

    This is the rule the whole repository is built around: a number that can
    change without the build going red is not a measurement, it is a rumour.
    An earlier version pinned 10 of roughly 45 published values, which meant
    most of the README could drift silently — so the pins now cover every
    figure a reader can see, including the confidence intervals and the
    fraction-of-ceiling column that make the raw correlations interpretable.
    """
    from evallens.harness.assertions import Pin, check
    rep = _report("correlation.json")
    pins = [
        Pin("corpus.items", 1600, 0, "README corpus line"),
        Pin("scorers_evaluated", 44, 0, "README headline"),
        Pin("run.n_scores", 76800, 0, "README run line"),
        Pin("run.n_errors", 0, 0, "README run line"),
        # 2,724 of 6,400 annotator cells. No solver upstream, so the rate is
        # exactly reproducible and the pin says so; the denominator is pinned
        # too, because a rate whose n moved is not the same rate.
        Pin.over_items("annotator_disagreement._overall.provable_disagreement_rate",
                       0.425625, 6400, "README ceiling section", items_of_slack=0),
        Pin("annotator_disagreement._overall.cells", 6400, 0, "README ceiling section"),
        Pin("results.coherence.0.summary_level.spearman", 0.424, 0.0005, "README results table"),
        Pin("results.coherence.0.summary_level.ci_low", 0.3837, 0.006, "README results table, CI"),
        Pin("results.coherence.0.summary_level.ci_high", 0.4657, 0.006, "README results table, CI"),
        Pin("results.coherence.0.system_level.spearman", 0.4294, 0.0005, "README system-level table"),
        Pin("results.coherence.0.ceiling_check.fraction_of_ceiling", 0.4393, 0.001, "README fraction-of-ceiling column"),
        Pin("human_ceiling.coherence.correlation_ceiling", 0.9652, 0.001, "README ceiling table"),
        Pin("human_ceiling.coherence.attenuation_ceiling", 0.9652, 0.001, "README ceiling table"),
        Pin("human_ceiling.coherence.tie_rank_ceiling", 0.9947, 0.001, "README ceiling table"),
        Pin("results.consistency.0.summary_level.spearman", -0.3908, 0.0005, "README results table"),
        Pin("results.consistency.0.summary_level.ci_low", -0.4339, 0.006, "README results table, CI"),
        Pin("results.consistency.0.summary_level.ci_high", -0.3475, 0.006, "README results table, CI"),
        Pin("results.consistency.0.system_level.spearman", -0.7382, 0.0005, "README system-level table"),
        Pin("results.consistency.0.ceiling_check.fraction_of_ceiling", 0.5787, 0.001, "README fraction-of-ceiling column"),
        Pin("human_ceiling.consistency.correlation_ceiling", 0.6753, 0.001, "README ceiling table"),
        Pin("human_ceiling.consistency.attenuation_ceiling", 0.99, 0.001, "README ceiling table"),
        Pin("human_ceiling.consistency.tie_rank_ceiling", 0.6753, 0.001, "README ceiling table"),
        Pin("results.fluency.0.summary_level.spearman", 0.3459, 0.0005, "README results table"),
        Pin("results.fluency.0.summary_level.ci_low", 0.2888, 0.006, "README results table, CI"),
        Pin("results.fluency.0.summary_level.ci_high", 0.4009, 0.006, "README results table, CI"),
        Pin("results.fluency.0.system_level.spearman", 0.6255, 0.0005, "README system-level table"),
        Pin("results.fluency.0.ceiling_check.fraction_of_ceiling", 0.4366, 0.001, "README fraction-of-ceiling column"),
        Pin("human_ceiling.fluency.correlation_ceiling", 0.7922, 0.001, "README ceiling table"),
        Pin("human_ceiling.fluency.attenuation_ceiling", 0.9759, 0.001, "README ceiling table"),
        Pin("human_ceiling.fluency.tie_rank_ceiling", 0.7922, 0.001, "README ceiling table"),
        Pin("results.relevance.0.summary_level.spearman", 0.4364, 0.0005, "README results table"),
        Pin("results.relevance.0.summary_level.ci_low", 0.3835, 0.006, "README results table, CI"),
        Pin("results.relevance.0.summary_level.ci_high", 0.4911, 0.006, "README results table, CI"),
        Pin("results.relevance.0.system_level.spearman", 0.7324, 0.0005, "README system-level table"),
        Pin("results.relevance.0.ceiling_check.fraction_of_ceiling", 0.464, 0.001, "README fraction-of-ceiling column"),
        Pin("human_ceiling.relevance.correlation_ceiling", 0.9406, 0.001, "README ceiling table"),
        Pin("human_ceiling.relevance.attenuation_ceiling", 0.9406, 0.001, "README ceiling table"),
        Pin("human_ceiling.relevance.tie_rank_ceiling", 0.9898, 0.001, "README ceiling table"),
        Pin("results.consistency.2.summary_level.spearman", 0.379, 0.0005, "README: the neural comparator on consistency"),
    ]
    failures = check(pins, rep)
    assert not failures, "\n  " + "\n  ".join(failures)


def test_bias_findings_have_not_drifted():
    from evallens.harness.assertions import Pin, check
    rep = _report("bias.json")
    pins = [
        Pin("human_length_bias.coherence.observational.length_spearman", 0.0874, 0.0005, "README: humans and length"),
        Pin("human_length_bias.consistency.observational.length_spearman", 0.095, 0.0005, "README: humans and length"),
        Pin("human_length_bias.fluency.observational.length_spearman", -0.0039, 0.0005, "README: humans and length"),
        Pin("human_length_bias.relevance.observational.length_spearman", 0.2461, 0.0005, "README: humans and length"),
        Pin("human_length_bias.consistency.compression.tie_probability", 0.6712, 0.001, "README: saturated benchmark"),
        Pin("human_length_bias.consistency.compression.effective_levels", 2.384, 0.005, "README: saturated benchmark"),
        Pin("detector_validation.planted_bias_slope_per_100w", 1.3329, 0.01, "README: detector fires"),
        Pin("detector_validation.unbiased_mock_slope_per_100w", -0.00034, 0.002, "README: detector quiet"),
        Pin("detector_validation.sensitivity.detection_threshold", 0.0235, 0.004, "README: detection band"),
        Pin("detector_validation.sensitivity.null_sd", 0.00786, 0.002, "README: null distribution"),
        Pin("detector_validation.sensitivity.n_null_draws", 40, 0, "README: null distribution"),
        Pin("detector_validation.sensitivity.n_items", 300, 0, "README: detector sample size"),
        Pin("detector_validation.sensitivity.smallest_detected_strength", 0.1, 0.001, "README: sensitivity floor"),
        # 53 flips of 100 seeded mock pairs: also solver-free, also exact.
        Pin.over_items("position_bias_harness.flip_rate", 0.53, 100,
                       "README: position harness", items_of_slack=0),
        Pin("position_bias_harness.pairs", 100, 0, "README: position harness"),
    ]
    failures = check(pins, rep)
    assert not failures, "\n  " + "\n  ".join(failures)


def test_redundant_and_constant_scorers_are_recorded_in_the_report():
    """Two scorers in the table are one signal. The JSON must say so.

    heur_novel_bigrams and heur_source_coverage_2 are exact complements
    (|rho| = 1) and sit at #1 and #2 in the consistency ranking. A reader
    scanning the table would count them as two pieces of evidence, so the
    report carries the warning rather than leaving it to the prose.
    """
    rep = _report("correlation.json")
    pairs = rep["redundant_scorer_pairs"]
    exact = [p for p in pairs if p["exact"]]
    assert exact, "the known exact-complement pair is not being detected"
    names = {frozenset((p["a"], p["b"])) for p in exact}
    assert frozenset(("heur_novel_bigrams", "heur_source_coverage_2")) in names
    top = rep["results"]["consistency"][0]
    assert "redundant_with" in top, "the top-ranked row must carry its twin"
    # Scorers with no discriminating power should be named, not quietly counted.
    assert set(rep["constant_scorers"]) == {"det_non_empty", "det_not_refusal"}


def test_no_tie_free_scorer_sits_above_its_bound():
    """A tie-free scorer above the bound means leakage or a bug — not impossibility.

    Scope matters and used to be missing here. The tie bound constrains
    *tie-free* scorers; a scorer with its own ties can reproduce the target's
    tie structure and legitimately reach 1.0. So heavily-tied scorers are
    exempted rather than silently held to a bound that does not apply to them.
    """
    rep = _report("correlation.json")
    tied = set(rep.get("heavily_tied_scorers", []))
    offenders = []
    for dim, rows in rep["results"].items():
        for r in rows:
            chk = r.get("ceiling_check")
            if r["scorer"] in tied or not chk or not chk["exceeds_ceiling"]:
                continue
            offenders.append(f"{dim}/{r['scorer']}: {chk['observed']:.4f} > "
                             f"{chk['ceiling']:.4f} ({chk['binding_bound']} bound)")
    assert not offenders, ("tie-free scorers above their bound — suspect label "
                           "leakage or noise-correlated error:\n  " + "\n  ".join(offenders))


def test_reported_correlations_are_finite_and_bounded():
    rep = _report("correlation.json")
    for dim, rows in rep["results"].items():
        for r in rows:
            for level in ("summary_level", "system_level"):
                v = r[level].get("spearman")
                if v is not None:
                    assert math.isfinite(v) and -1.0 <= v <= 1.0, f"{dim}/{r['scorer']}"
