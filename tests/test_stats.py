"""
The statistics, tested against cases whose answers are known in advance.

A statistics module is the easiest place in an evaluation system to be
confidently wrong, because every function returns a plausible float whatever
you feed it. So each test here has an answer derivable by hand: a perfect
monotone relationship must give rho = 1, a reconstruction of (1,1,2) must give
variance 2/9, and a detector pointed at a planted bias must fire.
"""

import math

import numpy as np
import pytest

from evallens.data.summeval import load
from evallens.harness.registry import Registry
from evallens.scorers import heuristic
from evallens.scorers.backends import LengthBiasedMock, MockBackend
from evallens.scorers.judge import GEvalJudge
from evallens.stats import agreement, bias, correlation


@pytest.fixture(scope="module")
def items():
    return load()


# ------------------------------------------------------------- correlation

def test_perfect_monotone_relationship_gives_rho_one():
    x = list(range(50))
    y = [v ** 3 for v in x]                 # monotone but very non-linear
    c = correlation.coefficients(x, y)
    assert c["spearman"] == pytest.approx(1.0)
    assert c["kendall_tau_b"] == pytest.approx(1.0)
    assert c["pearson"] < 0.98, "Pearson should be penalised by the non-linearity"


def test_reversed_relationship_gives_minus_one():
    x = list(range(30))
    assert correlation.coefficients(x, x[::-1])["spearman"] == pytest.approx(-1.0)


def test_constant_input_is_reported_as_degenerate_not_as_zero():
    c = correlation.coefficients([1] * 20, list(range(20)))
    assert c["degenerate"] and c["spearman"] is None


def test_bootstrap_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(1)
    h = rng.normal(size=400)
    s = h * 0.6 + rng.normal(size=400) * 0.8
    docs = [f"d{i % 40}" for i in range(400)]
    r = correlation.summary_level(list(s), list(h), docs, n_boot=400)
    assert r["ci_low"] < r["spearman"] < r["ci_high"]
    assert r["bootstrap_unit"] == "document"


def test_bootstrap_resamples_documents_not_rows():
    """Clustered resampling must widen the interval versus pretending independence."""
    rng = np.random.default_rng(2)
    # 20 documents, 20 highly-correlated rows each: rows are far from independent.
    h, s, docs = [], [], []
    for d in range(20):
        base = rng.normal()
        for _ in range(20):
            hv = base + rng.normal() * 0.1
            h.append(hv)
            s.append(hv + rng.normal() * 0.5)
            docs.append(f"d{d}")
    clustered = correlation.summary_level(s, h, docs, n_boot=400)
    naive = correlation.summary_level(s, h, [f"r{i}" for i in range(len(h))], n_boot=400)
    width = lambda r: r["ci_high"] - r["ci_low"]
    assert width(clustered) > width(naive)


def test_system_level_aggregates_to_one_point_per_system():
    items_n = 200
    r = correlation.system_level(list(range(items_n)), list(range(items_n)),
                                 [f"S{i % 8}" for i in range(items_n)])
    assert r["n_systems"] == 8 and r["level"] == "system"


# --------------------------------------------------------------- agreement

def test_annotation_structure_is_three_annotators_on_a_five_point_scale(items):
    s = agreement.verify_structure(items)
    assert s["structure_confirmed"]
    assert s["cells"] == 6400
    assert s["distinct_values"] == 13          # every k/3 from 3/3 to 15/3


def test_cell_reconstruction_is_exact_for_a_unique_triple():
    # 4/3 can only be (1,1,2): variance 2/9, and the annotators cannot have agreed.
    c = agreement.cell_bounds(4 / 3)
    assert c["n_consistent_triples"] == 1
    assert not c["unanimous_possible"]
    assert c["min_variance"] == pytest.approx(2 / 9)


def test_cell_reconstruction_admits_unanimity_only_for_integers():
    assert agreement.cell_bounds(3.0)["unanimous_possible"]
    assert agreement.cell_bounds(3.0)["min_variance"] == 0.0
    for frac in (1 / 3, 2 / 3):
        assert not agreement.cell_bounds(3 + frac)["unanimous_possible"]


def test_disagreement_rate_is_a_lower_bound_and_says_so(items):
    d = agreement.disagreement(items)
    o = d["_overall"]
    assert 0.0 < o["provable_disagreement_rate"] < 1.0
    assert "lower bound" in o["note"]
    # Non-integer means are exactly the provable cases, so the rate must equal
    # the fraction of cells whose mean is not a whole number.
    from evallens.data.summeval import DIMENSIONS
    non_int = sum(1 for it in items for dim in DIMENSIONS
                  if abs(it.human[dim] - round(it.human[dim])) > 1e-9)
    assert o["provably_disagreed"] == non_int


def test_ceiling_takes_the_tighter_of_two_bounds(items):
    c = agreement.ceiling(items)
    for dim in ("coherence", "consistency", "fluency", "relevance"):
        x = c[dim]
        assert 0.0 < x["correlation_ceiling"] <= 1.0
        assert x["correlation_ceiling"] == pytest.approx(
            min(x["attenuation_ceiling"], x["tie_rank_ceiling"]))
        assert x["max_reliability"] == pytest.approx(x["attenuation_ceiling"] ** 2, abs=1e-9)
    assert c["_method"]["bounds_correlation_with"].startswith("the true score")


def test_the_tie_bound_binds_where_the_dimension_is_saturated(items):
    """Consistency is 81.6% fives. A saturated target is harder to rank, not
    easier — and an attenuation-only ceiling gets that exactly backwards,
    because unanimous cells are consistent with zero annotator variance."""
    c = agreement.ceiling(items)
    assert c["consistency"]["binding_bound"] == "ties"
    assert c["consistency"]["tie_rank_ceiling"] < c["consistency"]["attenuation_ceiling"]
    assert c["coherence"]["binding_bound"] == "attenuation"


def test_rank_bound_is_one_when_there_are_no_ties_and_falls_with_ties():
    free = agreement.rank_bound(list(range(200)))
    assert free["rank_ceiling"] == pytest.approx(1.0)
    half = agreement.rank_bound([1] * 100 + [2] * 100)
    assert half["rank_ceiling"] < 0.9
    assert half["largest_tie_group_fraction"] == pytest.approx(0.5)


def test_ddof_correction_is_applied_to_the_annotator_variance(items):
    """Population variance of a triple understates its sample variance by 2/3."""
    c = agreement.ceiling(items)
    raw = float(np.mean([agreement.cell_bounds(it.human["relevance"])["min_variance"]
                         for it in items]))
    assert c["relevance"]["min_annotator_variance"] == pytest.approx(1.5 * raw)


def test_ceiling_check_flags_an_above_bound_correlation_without_calling_it_impossible(items):
    c = agreement.ceiling(items)
    hi = agreement.check_ceiling(0.999999, "relevance", c)
    assert hi["exceeds_ceiling"]
    # The bound is on correlation with the TRUE score. A scorer that partly
    # reproduces annotator noise can legitimately exceed it, so the report must
    # not claim impossibility.
    assert "not impossibility" in hi["interpretation"]
    assert not agreement.check_ceiling(0.30, "relevance", c)["exceeds_ceiling"]


def test_a_scorer_that_is_the_human_mean_exceeds_the_bound(items):
    """The honest falsification of 'above the ceiling means a bug'.

    Correlating the human mean with itself gives 1.0, above every bound, and
    is not a bug — it is what happens when the scorer sees the labels. The
    bound limits correlation with the true score, not with the noisy mean.
    """
    from evallens.stats import correlation
    hv = [it.human["consistency"] for it in items]
    rho = correlation.coefficients(hv, hv)["spearman"]
    c = agreement.ceiling(items)
    assert rho == pytest.approx(1.0)
    assert agreement.check_ceiling(rho, "consistency", c)["exceeds_ceiling"]


# -------------------------------------------------------------------- bias

def test_compression_counts_ties_and_effective_levels():
    c = bias.compression([1.0] * 90 + [2.0] * 10)
    assert c["distinct_values"] == 2
    assert c["tie_probability"] == pytest.approx(0.9 ** 2 + 0.1 ** 2)
    assert 1.0 < c["effective_levels"] < 2.0


def test_compression_of_a_uniform_scorer_uses_the_whole_scale():
    c = bias.compression(list(range(1, 6)), scale=(1, 5))
    assert c["scale_used_fraction"] == pytest.approx(1.0)
    assert c["effective_levels"] == pytest.approx(5.0)


def test_observational_bias_separates_the_human_confound():
    """If a scorer is length only, controlling for humans must not remove it."""
    rng = np.random.default_rng(3)
    lengths = rng.integers(20, 200, size=400).astype(float)
    human = lengths * 0.002 + rng.normal(size=400)          # humans mildly prefer long
    scorer = lengths.copy()                                  # scorer is pure length
    o = bias.observational(list(scorer), list(lengths), list(human))
    assert o["length_spearman"] > 0.99
    assert o["length_spearman_controlling_for_human"] > 0.9


def test_controlled_dose_response_fires_on_a_planted_bias(items):
    """The detector, validated against a bias of known sign and magnitude.

    This is the test that licenses every null result the bias study reports.
    An earlier revision of the planted-bias mock injected its bias only into
    generate(), which a G-Eval judge never calls — the detector correctly
    measured ~0 and the harness, not the detector, was wrong.
    """
    sample = items[:120]
    planted = bias.dose_response(GEvalJudge(LengthBiasedMock(strength=0.9),
                                            "coherence"), sample, doses=(0, 1, 2, 4))
    neutral = bias.dose_response(GEvalJudge(MockBackend(), "coherence"),
                                 sample, doses=(0, 1, 2, 4))
    assert planted["score_change_per_100_words"] > 0.5
    assert abs(neutral["score_change_per_100_words"]) < 0.05
    means = [d["mean_score"] for d in planted["doses"]]
    assert means == sorted(means), "planted bias should rise monotonically with padding"


def test_word_count_responds_exactly_to_padding(items):
    """A known-answer check on the perturbation machinery itself."""
    r = Registry()
    heuristic.register_all(r)
    dr = bias.dose_response(r.get("heur_word_count"), items[:40], doses=(0, 1, 2))
    # Score IS the word count, so score-change per 100 words must be 100.
    assert dr["score_change_per_100_words"] == pytest.approx(100.0, rel=1e-6)


def test_padding_adds_words_and_truncation_removes_them(items):
    it = items[0]
    base = len(it.summary.split())
    assert len((it.summary + " " + bias.pad(it, 2)).split()) > base
    assert len(bias.truncate_to(it, 0.5).split()) <= math.ceil(base / 2)


def test_stratification_holds_quality_roughly_fixed(items):
    lengths = [len(i.summary.split()) for i in items]
    human = [i.human["relevance"] for i in items]
    s = bias.stratified(lengths, lengths, human, n_bands=4)
    assert len(s["bands"]) >= 2
    for b in s["bands"]:
        assert b["n"] >= 20
        assert b["length_spearman"] > 0.9      # scorer IS length, within any band
