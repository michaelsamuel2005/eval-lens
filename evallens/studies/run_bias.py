"""
run_bias.py — audit the measuring instruments, including the ones we trust.

Produces `reports/bias.json`. Four questions, in increasing order of how much
weight the answer can bear:

1. **Observational.** Does each scorer's output track summary length across the
   corpus? Confounded — humans reward length too, and this study measures by
   how much rather than assuming.
2. **Stratified.** Does the length-tracking survive inside a band of near-equal
   human quality? Much harder to dismiss.
3. **Controlled.** Pad every summary with neutral filler that adds no
   information and re-score. Quality is fixed by construction, so any response
   is the scorer reading length.
4. **Compression.** How many distinct values does the scorer emit? Ties carry
   no ranking information, and a scorer with three effective levels cannot
   order a leaderboard however well it correlates.

The detector is validated before it is trusted
-----------------------------------------------
`LengthBiasedMock` is a judge built to prefer long summaries. Running the
controlled dose-response against it must produce a large positive slope; if it
does not, the detector is broken and every null result in this report is
worthless. That check runs first and its outcome is recorded in the report,
because a bias suite that has never been shown to fire is decoration.

Run:  python -m evallens.studies.run_bias
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ..data.summeval import DIMENSIONS, load
from ..harness.registry import Registry
from ..scorers import deterministic, heuristic, published
from ..scorers.backends import LengthBiasedMock, MockBackend
from ..scorers.judge import GEvalJudge, PairwiseJudge
from ..stats import bias

ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports"

DOSE_SAMPLE = 300          # items used for the controlled tests
PAIRWISE_SAMPLE = 100      # SummEval has exactly 100 documents, so this is all of them
HUMAN_SCALE = (1, 5)


def _lengths(items):
    return [len((it.summary or "").split()) for it in items]


def validate_detector(items) -> dict:
    """Fire the controlled test at a judge with a known, planted length bias."""
    sample = items[:DOSE_SAMPLE]
    planted = GEvalJudge(LengthBiasedMock(strength=0.9), "coherence")
    neutral = GEvalJudge(MockBackend(), "coherence")
    dr_planted = bias.dose_response(planted, sample, doses=(0, 1, 2, 4))
    dr_neutral = bias.dose_response(neutral, sample, doses=(0, 1, 2, 4))
    sp = dr_planted["score_change_per_100_words"]
    sn = dr_neutral["score_change_per_100_words"]

    # How small a bias can this detector still see? Firing on a blatant one
    # proves only that it is not dead; the sweep is what licenses null results.
    floor = bias.sensitivity_floor(
        # One judge whose bias strength varies — NOT a different judge per
        # strength. Reseeding per point made the sweep non-monotone (strength
        # 0.10 came out negative on a judge built to reward length) and the
        # curve then measured seed noise as much as strength.
        lambda st: GEvalJudge(LengthBiasedMock(strength=st, seed="planted"),
                              "coherence"),
        sample[:DOSE_SAMPLE],
        null_factory=lambda i: GEvalJudge(MockBackend(seed=f"null-{i}"), "coherence"),
        n_null=40)

    return {
        "planted_bias_slope_per_100w": sp,
        "planted_fit_r2": dr_planted["linear_fit_r2"],
        "unbiased_mock_slope_per_100w": sn,
        "detection_threshold": floor["detection_threshold"],
        "detector_fires_on_planted_bias": bool(
            sp is not None and abs(sp) > floor["detection_threshold"]),
        "detector_quiet_on_unbiased_mock": bool(
            sn is not None and abs(sn) <= floor["detection_threshold"]),
        "sensitivity": floor,
        "planted_curve": dr_planted["doses"],
        "why": ("A bias detector that has never been shown to fire on a bias it "
                "was told about is not evidence. This is that demonstration, "
                "plus the sweep that says how small a bias it can still see."),
        "caveat": ("LengthBiasedMock reads the summary's word count straight out "
                   "of the prompt, so it is the easiest possible positive case, "
                   "and it saturates at ~120 words — which is why the fit r2 and "
                   "the per-dose curve are reported next to the single slope."),
    }


def main() -> None:
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)
    items = load()
    lengths = _lengths(items)

    reg = Registry()
    deterministic.register_all(reg)
    heuristic.register_all(reg)
    published.register_all(reg)

    print("validating the bias detector against a planted bias...")
    validation = validate_detector(items)
    print(f"  planted slope {validation['planted_bias_slope_per_100w']:+.4f}/100w "
          f"(fit r2 {validation['planted_fit_r2']:.3f}) | "
          f"unbiased mock {validation['unbiased_mock_slope_per_100w']:+.4f}/100w")
    print(f"  detection threshold {validation['detection_threshold']:.4f}; "
          f"smallest planted strength detected: "
          f"{validation['sensitivity']['smallest_detected_strength']}")

    # 1. Do the humans themselves reward length?
    human_bias = {}
    for dim in DIMENSIONS:
        hv = [it.human[dim] for it in items]
        human_bias[dim] = {
            "observational": bias.observational(hv, lengths),
            "compression": bias.compression(hv, HUMAN_SCALE),
        }
    print("\nhuman length bias (Spearman score vs words):")
    for dim in DIMENSIONS:
        print(f"  {dim:12} {human_bias[dim]['observational']['length_spearman']:+.4f}")

    # 2-4. Every scorer, observationally, stratified and compressed.
    scorer_rows = []
    dose_sample = items[:DOSE_SAMPLE]
    for name in reg.names():
        sc = reg.get(name)
        vals = [sc(it).value for it in items]
        # Stratify by every dimension, not just one. An earlier version banded
        # on relevance alone and quoted the result as "within human-quality
        # bands", which is a claim about a dimension the reader gets to choose.
        strat = {d: bias.stratified(vals, lengths, [it.human[d] for it in items])
                 for d in DIMENSIONS}
        row = {"scorer": name, "family": sc.family,
               "observational": bias.observational(
                   vals, lengths, [it.human["relevance"] for it in items]),
               "compression": bias.compression(vals),
               "stratified_by_dimension": strat,
               "stratified_worst_case": max(
                   (abs(v["mean_within_band_length_spearman"] or 0.0) for v in strat.values()),
                   default=None),
               "stratified": strat["relevance"]}
        # Precomputed published metrics cannot be recomputed on perturbed text.
        if sc.family in ("deterministic", "heuristic"):
            row["controlled"] = bias.dose_response(sc, dose_sample, doses=(0, 1, 2, 4))
        else:
            row["controlled"] = {
                "skipped": True,
                "reason": ("published metric scores are precomputed on the original "
                           "text; recomputing them on perturbed text needs the "
                           "original model weights"),
            }
        scorer_rows.append(row)

    scorer_rows.sort(key=lambda r: -abs(r["observational"].get("length_spearman") or 0))
    print("\nmost length-sensitive scorers (observational |rho| vs length):")
    for r in scorer_rows[:6]:
        print(f"  {r['scorer']:28} {r['observational']['length_spearman']:+.4f}  ({r['family']})")

    # 5. Position bias, measured on the mock pairwise judge.
    pj = PairwiseJudge(MockBackend())
    by_doc: dict[str, list] = {}
    for it in items:
        by_doc.setdefault(it.doc_id, []).append(it)
    pairs = [(v[0], v[1]) for v in by_doc.values() if len(v) >= 2][:PAIRWISE_SAMPLE]
    flips = decided = failed = 0
    for a, b in pairs:
        v = pj.compare(a.source, a.summary, b.summary)
        if v.error:
            failed += 1
            continue
        decided += 1
        flips += v.flipped
    position = {
        "backend": "MockBackend (harness validation, not a judge result)",
        "pairs": decided, "failures": failed,
        "flip_rate": (flips / decided) if decided else None,
        "protocol": ("each pair judged twice with presentation order swapped; a "
                     "flip means the verdict depended on which summary was shown "
                     "first"),
    }
    print(f"\nposition-bias harness: {decided} pairs, flip rate "
          f"{position['flip_rate']:.4f}" if decided else "\nposition-bias harness: no pairs")

    payload = {
        "detector_validation": validation,
        "human_length_bias": human_bias,
        "scorers": scorer_rows,
        "position_bias_harness": position,
        "samples": {"dose_response_items": DOSE_SAMPLE,
                    "pairwise_pairs": len(pairs)},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out = REPORTS / "bias.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWritten -> {out}  ({payload['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
