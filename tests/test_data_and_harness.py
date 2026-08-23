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
    """
    from evallens.harness.assertions import Pin, check
    rep = _report("correlation.json")
    pins = [
        Pin("corpus.items", 1600, 0, "README corpus table"),
        Pin("annotator_disagreement._overall.provable_disagreement_rate",
            0.4256, 0.0002, "README, human ceiling section"),
        Pin("results.consistency.0.summary_level.spearman", -0.3908, 0.0005,
            "README headline: heuristic ties neural metrics on consistency"),
        Pin("results.coherence.0.summary_level.spearman", 0.4240, 0.0005,
            "README results table"),
        Pin("results.relevance.0.summary_level.spearman", 0.4364, 0.0005,
            "README results table"),
        Pin("results.fluency.0.summary_level.spearman", 0.3459, 0.0005,
            "README results table"),
        Pin("human_ceiling.relevance.correlation_ceiling", 0.9608, 0.001,
            "README, ceiling column"),
    ]
    failures = check(pins, rep)
    assert not failures, "\n  " + "\n  ".join(failures)


def test_bias_findings_have_not_drifted():
    from evallens.harness.assertions import Pin, check
    rep = _report("bias.json")
    pins = [
        Pin("human_length_bias.relevance.observational.length_spearman", 0.2461,
            0.0005, "README: humans reward length on relevance"),
        Pin("human_length_bias.consistency.compression.tie_probability", 0.671,
            0.001, "README: humans barely discriminate on consistency"),
        Pin("detector_validation.planted_bias_slope_per_100w", 1.3329, 0.01,
            "README: the detector fires on a planted bias"),
    ]
    failures = check(pins, rep)
    assert not failures, "\n  " + "\n  ".join(failures)


def test_no_scorer_beats_the_human_ceiling():
    """Exceeding a deliberately generous upper bound means a bug, not a triumph."""
    rep = _report("correlation.json")
    offenders = []
    for dim, rows in rep["results"].items():
        for r in rows:
            chk = r.get("ceiling_check")
            if chk and chk["exceeds_ceiling"]:
                offenders.append(f"{dim}/{r['scorer']}: {chk['observed']:.4f} "
                                 f"> {chk['ceiling']:.4f}")
    assert not offenders, "scorers above the attenuation bound:\n  " + "\n  ".join(offenders)


def test_reported_correlations_are_finite_and_bounded():
    rep = _report("correlation.json")
    for dim, rows in rep["results"].items():
        for r in rows:
            for level in ("summary_level", "system_level"):
                v = r[level].get("spearman")
                if v is not None:
                    assert math.isfinite(v) and -1.0 <= v <= 1.0, f"{dim}/{r['scorer']}"
