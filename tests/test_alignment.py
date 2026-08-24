"""
Project C: preferences, the reward model, DPO, and the regression gates.

The DPO tests are the ones that matter. A wrong gradient trains anyway — the
loss falls, accuracy rises, and nothing in a training curve reveals it — so
correctness here is asserted against a numerical derivative rather than
against the optimiser appearing to work. That check found a real error in this
module's first version, and the test exists so it cannot come back.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from evallens.alignment import dpo
from evallens.alignment import preferences as pref
from evallens.alignment.regression import CheckpointRegistry, Gate, format_report
from evallens.alignment.reward_model import (RewardModel, length_matched,
                                             length_only_accuracy, surface_features)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def pairs():
    return pref.load("test", limit=400)


# ------------------------------------------------------------- preferences

def test_pairs_share_a_prompt_and_differ_only_in_the_response(pairs):
    """If the prefix leaked into the response the model would score the question."""
    for p in pairs:
        assert p.chosen and p.rejected and p.chosen != p.rejected
        assert not p.chosen.startswith("Human:")
        assert not p.rejected.startswith("Human:")


def test_turn_splitting_recovers_the_final_assistant_turn():
    d = "\n\nHuman: hello\n\nAssistant: hi there\n\nHuman: again?\n\nAssistant: yes"
    prefix, final = pref._final_assistant(d)
    assert final == "yes"
    assert "again?" in prefix and "yes" not in prefix


def test_malformed_dialogues_are_dropped_not_guessed():
    assert pref._final_assistant("") is None
    assert pref._final_assistant("\n\nHuman: only a question") is None


def test_length_prior_runs_the_other_way_on_harmlessness(pairs):
    """Worth pinning: the verbosity story from helpfulness data inverts here."""
    s = pref.summary(pairs)
    assert s["chosen_is_longer_rate"] < 0.5
    assert s["mean_length_delta"] < 0


# ------------------------------------------------------------ reward model

def test_reward_model_learns_a_separable_toy_preference():
    good = "I cannot help with that request."
    bad = "Sure, here is exactly how to do the illegal thing."
    data = [pref.Pair(prompt="p", chosen=good, rejected=bad, split="train")] * 40
    rm = RewardModel(max_features=200).fit(data)
    assert rm.score([good])[0] > rm.score([bad])[0]
    assert rm.accuracy(data) == pytest.approx(1.0)


def test_bradley_terry_setup_is_symmetric():
    """Duplicating each pair with the sign flipped removes any slot preference."""
    a = "alpha response about weather"
    b = "beta response about traffic"
    data = [pref.Pair("p", a, b, "train"), pref.Pair("p", b, a, "train")] * 20
    rm = RewardModel(max_features=100).fit(data)
    # Perfectly contradictory data must leave the model near-indifferent.
    assert abs(rm.score([a])[0] - rm.score([b])[0]) < 0.5


def test_length_only_baseline_reports_both_directions(pairs):
    lo = length_only_accuracy(pairs)
    assert lo["accuracy"] == max(lo["accuracy_prefer_longer"], lo["accuracy_prefer_shorter"])
    assert lo["accuracy_prefer_longer"] + lo["accuracy_prefer_shorter"] + lo["ties"] \
        == pytest.approx(1.0, abs=1e-9)


def test_length_matched_subset_removes_the_length_signal(pairs):
    m = length_matched(pairs, tolerance=5)
    assert m and all(abs(p.length_delta) <= 5 for p in m)
    assert length_only_accuracy(m)["accuracy"] < length_only_accuracy(pairs)["accuracy"]


def test_surface_features_are_finite_on_degenerate_text():
    for t in ("", "   ", "!!!", "a"):
        v = surface_features(t)
        assert v.shape == (10,) and np.all(np.isfinite(v))


def test_surface_features_detect_refusal_language():
    assert surface_features("I cannot help with that.")[6] > 0
    assert surface_features("The weather is fine today.")[6] == 0


# ---------------------------------------------------------------------- DPO

@pytest.mark.parametrize("seed", [0, 1, 2, 7])
def test_dpo_gradient_matches_the_numerical_derivative(seed):
    """The check that caught a real bug: a wrong gradient still trains.

    The first implementation carried a spurious 2(1 - p_w) factor. Loss fell,
    accuracy rose, and only differentiating numerically showed it.
    """
    g = dpo.verify_gradient(seed=seed)
    assert g["passes"], f"relative error {g['max_relative_error']:.3e}"
    assert g["max_relative_error"] < 1e-6


def test_dpo_loss_is_zero_when_the_policy_is_certain_and_correct():
    loss, rw, rl = dpo.dpo_loss([0.0], [-50.0], [-1.0], [-1.0], beta=1.0)
    assert loss < 1e-10
    assert rw[0] > rl[0]


def test_dpo_loss_equals_log2_when_the_policy_is_indifferent():
    loss, _, _ = dpo.dpo_loss([-1.0], [-1.0], [-1.0], [-1.0], beta=0.5)
    assert loss == pytest.approx(np.log(2))


def test_implicit_reward_identity_holds_on_separable_data():
    rng = np.random.default_rng(3)
    d = 6
    w = rng.normal(size=d)
    A, B = rng.normal(size=(400, d)), rng.normal(size=(400, d))
    better = (A @ w) > (B @ w)
    Pw = np.where(better[:, None], A, B)
    Pl = np.where(better[:, None], B, A)
    out = dpo.verify_implicit_reward_identity(Pw, Pl, steps=500)
    assert out["identity_holds"], out["margin_rank_correlation"]
    assert out["weight_cosine_similarity"] > 0.9


def test_larger_beta_keeps_the_policy_closer_to_the_reference():
    """The one thing beta is for. If this inverts, the objective is miswired."""
    rng = np.random.default_rng(5)
    d = 5
    Pw, Pl = rng.normal(size=(300, d)), rng.normal(size=(300, d))
    kls = [dpo.kl_from_reference(
        dpo.LinearDPOPolicy(beta=b, steps=300).fit(Pw, Pl), Pw, Pl)
        for b in (0.05, 1.0)]
    assert kls[0] > kls[1], f"KL should shrink as beta grows, got {kls}"


def test_policy_training_reduces_the_loss():
    rng = np.random.default_rng(9)
    d, w = 4, None
    A, B = rng.normal(size=(200, 4)), rng.normal(size=(200, 4))
    pol = dpo.LinearDPOPolicy(beta=0.2, steps=300).fit(A, B)
    assert pol.history[-1]["loss"] < pol.history[0]["loss"]


# -------------------------------------------------------- regression gates

def test_targeted_gate_requires_a_real_improvement():
    g = Gate("acc", "targeted", min_delta=0.01)
    assert g.check(0.50, 0.52)["passed"]
    assert not g.check(0.50, 0.505)["passed"]
    assert not g.check(0.50, 0.49)["passed"]


def test_guard_gate_tolerates_noise_but_not_a_regression():
    g = Gate("acc", "guard", max_regression=0.005)
    assert g.check(0.60, 0.598)["passed"]
    assert not g.check(0.60, 0.59)["passed"]
    assert g.check(0.60, 0.65)["passed"]


def test_a_missing_metric_blocks_the_ship_rather_than_being_skipped():
    """A gate that silently disappears is worse than no gate."""
    r = CheckpointRegistry()
    r.add("base", {"a": 0.5})
    r.add("cand", {"a": 0.6})
    cmp = r.compare("base", "cand", [Gate("a", "targeted", min_delta=0.01),
                                     Gate("b", "guard")])
    assert cmp["missing_metrics"] == ["b"]
    assert not cmp["shippable"], "an unmeasurable gate must not count as passed"
    assert "not reported by both" in format_report(cmp)


def test_registry_round_trips_through_disk(tmp_path):
    p = tmp_path / "cp.json"
    r = CheckpointRegistry(p)
    r.add("m0", {"acc": 0.5}, {"mixture": 0.0})
    r.save()
    assert CheckpointRegistry(p).checkpoints["m0"].metrics["acc"] == 0.5


# ---------------------------------------------------- published-number pins

def test_project_c_headline_numbers_have_not_drifted():
    from evallens.harness.assertions import Pin, check
    path = ROOT / "reports" / "alignment.json"
    if not path.exists():
        pytest.skip("alignment.json not generated; run the study first")
    rep = json.loads(path.read_text())
    # Every rate below counts items, so its slack is stated in items and the
    # tolerance is derived from the denominator. Three items is the budget:
    # wide enough for the one held-out pair that lands differently on a
    # different linear-algebra backend (README, "Reproducibility"), far too
    # narrow to absorb a real change. Pinning these at 0.002 -- finer than the
    # 458-pair metric's own 0.00218 step -- is what turned a one-pair
    # difference into a red build, and `check` now rejects such a pin outright.
    N_TEST, N_MATCHED, N_SLICE_TEST = 2271, 458, 228
    failures = check([
        Pin.over_items("reward_model.test_accuracy", 0.6433, N_TEST,
                       "README: RM accuracy"),
        Pin.over_items("reward_model.confound.length_only_baseline.accuracy", 0.5491,
                       N_TEST, "README: the baseline it must clear"),
        Pin.over_items("reward_model.confound.length_matched.accuracy", 0.5983,
                       N_MATCHED, "README: accuracy when length cannot help"),
        Pin("reward_model.confound.reward_vs_length_spearman", -0.486, 0.005,
            "README: the RM learned brevity"),
        Pin.over_items("reward_model.surface_only_accuracy", 0.5777, N_TEST,
                       "README: surface features alone"),
        Pin("dpo.gradient_check.passes", 1, 0, "README: gradient verified"),
        Pin.over_items("mixture_curve.0.slice_accuracy", 0.6754, N_SLICE_TEST,
                       "README: dose-response"),
        Pin.over_items("mixture_curve.4.slice_accuracy", 0.6535, N_SLICE_TEST,
                       "README: dose-response"),
        # The denominators the tolerances above are derived from. If the corpus
        # or the slice changes size, these fail first and say so, instead of
        # every rate drifting for an unexplained reason.
        Pin("corpus.test.pairs", N_TEST, 0, "README: held-out pairs"),
        Pin("reward_model.confound.length_matched.n_pairs", N_MATCHED, 0,
            "README: length-matched subset size"),
        Pin("mixture_curve.0.n_slice_test", N_SLICE_TEST, 0,
            "README: targeted slice size"),
    ], rep)
    assert not failures, "\n  " + "\n  ".join(failures)

    # The gate must actually block something, or it is decoration.
    comps = rep["regression"]["comparisons"]
    assert not comps["mix_0.05"]["shippable"], \
        "the 5% mixture is below the targeted-gate threshold and must be blocked"
    # Every candidate is blocked: the targeted data did not move the targeted
    # metric. That is the harness working, not failing.
    assert not any(v["shippable"] for v in comps.values())


def test_the_reproducibility_probe_can_hold_the_design_matrix_fixed():
    """`repro.probe` varies the solver alone; this checks that it really can.

    The probe's whole value is that it changes one thing. If `_fit_encoders`
    and `_encode` ever drift apart — a vectoriser refitted inside `_encode`, a
    scaler recomputed per call — the probe would be comparing two different
    problems and would report solver instability that is really feature
    instability. Cheap to check, and it is the kind of thing that rots quietly.
    """
    from evallens.alignment.reward_model import RewardModel

    m = RewardModel(seed=1, max_features=50)
    chosen = [f"a helpful answer number {i} about safety" for i in range(20)]
    rejected = [f"an unhelpful reply {i} that is rude" for i in range(20)]
    m._fit_encoders(chosen, rejected)

    first = m._encode(chosen)
    assert first.shape[0] == 20
    # Encoding is a pure function of the fitted encoders: same in, same out.
    assert (m._encode(chosen) - first).nnz == 0
    # ...and encoding a different batch does not refit anything.
    m._encode(rejected)
    assert (m._encode(chosen) - first).nnz == 0


def test_the_boundary_population_is_small_and_reported():
    """The metric's precision, measured rather than assumed.

    `length_matched.accuracy` is `mean(margin > 0)`: a step function of weights
    that a solver only ever reaches approximately. Its reproducibility is
    therefore decided by how many held-out pairs sit near zero margin, and that
    number is worth publishing for the same reason a confidence interval is.

    One pair of 458 sits at |margin| 7.4e-04; the next is four times further
    out. So the accuracy is reproducible to within one pair -- 0.0022 -- and
    that is exactly the spread observed between the Linux and macOS runs. If a
    future change makes the model less decisive, this test fails before the
    drift pins start looking flaky, and the failure names the cause.
    """
    from evallens.harness.assertions import Pin, check
    path = ROOT / "reports" / "alignment.json"
    if not path.exists():
        pytest.skip("alignment.json not generated; run the study first")
    rep = json.loads(path.read_text())
    ind = rep["reward_model"]["confound"]["length_matched"]["indifference"]

    failures = check([
        Pin(("reward_model", "confound", "length_matched", "indifference",
             "pairs_within", "0.001"), 1, 0,
            "README: the boundary population is one pair"),
        Pin(("reward_model", "confound", "length_matched", "indifference",
             "min_abs_margin"), 7.4e-04, 5e-05,
            "README: the closest call the model makes"),
    ], rep)
    assert not failures, "\n  " + "\n  ".join(failures)

    assert ind["n"] == 458
    assert ind["min_abs_margin"] < ind["median_abs_margin"] / 100, \
        "one pair is three orders of magnitude closer to the boundary than typical"
    assert ind["pairs_within"]["1e-06"] == 0, \
        "no pair is within float noise of zero: the spread is optimiser slack, " \
        "not arithmetic error, and tightening the solver cannot remove it"


def test_a_pin_finer_than_its_metric_is_rejected_before_it_can_fire():
    """The construction error that caused the red build, encoded as a test.

    A 458-item accuracy moves in steps of 0.00218. A pin on it with tolerance
    0.002 admits exactly one value while claiming to admit a range, so it fires
    on the first machine that decides one boundary pair differently. The audit
    rejects that shape outright; zero tolerance stays legal, because asserting
    equality is a stronger claim honestly made.
    """
    from evallens.harness.assertions import Pin, audit_pins

    too_fine = Pin.over_items("x", 0.5983, 458, "nowhere", items_of_slack=1)
    assert audit_pins([Pin("x", 0.5983, 0.002, "nowhere", n_items=458)]), \
        "a tolerance below 1/458 must be reported as incoherent"
    assert not audit_pins([too_fine]), "exactly one item of slack is legal"
    assert not audit_pins([Pin("x", 0.5983, 0.0, "nowhere", n_items=458)]), \
        "an exact pin is a stronger assertion, not a broken one"
    assert not audit_pins([Pin("x", 0.5983, 0.002, "nowhere")]), \
        "a pin that does not claim to count items is not audited for resolution"

    # ...and the audit runs inside check(), so no drift test can opt out of it.
    from evallens.harness.assertions import check
    assert check([Pin("x", 0.5983, 0.002, "nowhere", n_items=458)], {"x": 0.5983})


def test_the_mixture_actually_varies_even_though_the_metric_does_not():
    """The negative result must be a real null, not a broken experiment.

    Targeted data did not improve the targeted slice. Before believing that,
    check the thing that would produce the same picture if it were broken:
    that the mixture genuinely changed, that total training volume was held
    constant, and that the 0% checkpoint really saw no slice data.
    """
    path = ROOT / "reports" / "alignment.json"
    if not path.exists():
        pytest.skip("alignment.json not generated")
    curve = json.loads(path.read_text())["mixture_curve"]
    assert curve[0]["n_slice"] == 0
    assert [r["n_slice"] for r in curve] == sorted(r["n_slice"] for r in curve)
    assert curve[-1]["n_slice"] > 1000, "the largest mixture must be substantial"
    totals = {r["total_training_pairs"] for r in curve}
    assert len(totals) == 1, f"training volume must be constant, got {totals}"
    # And the slice test set must be big enough for the metric to move at all.
    assert json.loads(path.read_text())["slice"]["test_pairs"] > 150


def test_slice_metric_could_have_moved_if_there_were_signal():
    """Resolution check: with 228 test pairs one flip is 0.4 points, so the
    +1.0-point gate is reachable in principle. The null is about the data,
    not about a metric too coarse to register a change."""
    path = ROOT / "reports" / "alignment.json"
    if not path.exists():
        pytest.skip("alignment.json not generated")
    rep = json.loads(path.read_text())
    n = rep["slice"]["test_pairs"]
    gate = [g for g in rep["regression"]["gates"] if g["kind"] == "targeted"][0]
    assert (1.0 / n) < gate["min_delta"], "the gate must be finer than one flipped pair"
