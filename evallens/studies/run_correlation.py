"""
run_correlation.py — the main table: which scorers track expert judgment?

Produces `reports/correlation.json`, from which every number in the README is
read. Nothing in this study samples, so re-running it on the same corpus is
bit-for-bit reproducible and the drift pins in `tests/` can be tight.

One deliberate exclusion. A judge driven by `MockBackend` is run at the end,
but its correlations are written to a separate `harness_validation` block and
never into the results table. A mock judge's agreement with humans is a
property of a hash function. Putting it in the same table as a real result,
even labelled, is how a number escapes into a slide deck.

Run:  python -m evallens.studies.run_correlation
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ..data.summeval import DIMENSIONS, load, summary, verify_provenance
from ..harness.registry import Registry
from ..harness.runner import run
from ..scorers import deterministic, heuristic, published
from ..scorers.backends import MockBackend
from ..scorers.judge import register_pointwise
from ..stats import agreement, correlation

ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports"
N_BOOT = 2000


def build_registry(include_mock_judge: bool = True) -> Registry:
    reg = Registry()
    deterministic.register_all(reg)
    heuristic.register_all(reg)
    published.register_all(reg)
    if include_mock_judge:
        register_pointwise(MockBackend(), reg, prefix="mockjudge_geval")
    return reg


def _find_redundant(values: dict[str, list], threshold: float = 0.99) -> list[dict]:
    """Pairs of scorers whose rank orderings are (near-)identical."""
    import numpy as np
    from scipy import stats
    names = sorted(values)
    arrs = {n: np.array([np.nan if v is None else float(v) for v in values[n]])
            for n in names}
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = arrs[a], arrs[b]
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 10 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
                continue
            rho = float(stats.spearmanr(x[m], y[m]).statistic)
            if abs(rho) > threshold:
                out.append({"a": a, "b": b, "spearman": rho,
                            "exact": abs(abs(rho) - 1.0) < 1e-9})
    return sorted(out, key=lambda r: -abs(r["spearman"]))


def collect(items, reg: Registry, names: list[str]) -> dict[str, list]:
    return {n: [reg.get(n)(it).value for it in items] for n in names}


def main() -> None:
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)

    prov = verify_provenance()
    if prov["human_scores_identical"] != prov["human_scores_cross_checked"]:
        raise SystemExit("provenance check failed; refusing to publish numbers")

    items = load()
    reg = build_registry()
    real = [n for n in reg.names() if not n.startswith("mockjudge_")]
    mock = [n for n in reg.names() if n.startswith("mockjudge_")]

    print(f"corpus: {len(items)} items | scorers: {len(real)} real "
          f"+ {len(mock)} mock-judge (validation only)")

    run_result = run(items, reg, run_id=f"correlation-{int(t0)}",
                     telemetry_path=REPORTS / "telemetry_correlation.jsonl",
                     cache_path=REPORTS / ".cache_correlation.json")
    print(f"telemetry: {run_result.n_scores} scores, {run_result.n_errors} errors")

    values = collect(items, reg, real)
    mock_values = collect(items, reg, mock)

    struct = agreement.verify_structure(items)
    if not struct["structure_confirmed"]:
        raise SystemExit("annotation structure not as assumed; ceiling would be invalid")
    ceilings = agreement.ceiling(items)
    disagree = agreement.disagreement(items)

    # Find scorers that are the same signal wearing two names. Two of them sit
    # at #1 and #2 in the consistency table with |rho| = 1.000000 between them,
    # and a results table that presents those as two pieces of evidence is
    # double-counting. Detected here so the JSON carries the warning, not just
    # the prose.
    redundant = _find_redundant(values)
    if redundant:
        print(f"  redundant scorer pairs (|rho| > 0.99): {len(redundant)}")
        for r in redundant[:3]:
            print(f"    {r['a']} <-> {r['b']}  rho={r['spearman']:+.6f}"
                  f"{'  (EXACT)' if r['exact'] else ''}")

    tie_probs = {n: agreement.tie_probability(v) for n, v in values.items()}
    heavily_tied = sorted(n for n, t in tie_probs.items() if t > 0.05)
    if heavily_tied:
        print(f"  heavily-tied scorers, exempt from the tie bound: {len(heavily_tied)}")

    constant = [n for n, v in values.items()
                if len({x for x in v if x is not None}) <= 1]
    if constant:
        print(f"  constant scorers (no discriminating power): {constant}")

    results: dict[str, list[dict]] = {}
    for dim in DIMENSIONS:
        rows = correlation.compare(items, values, dim, n_boot=N_BOOT)
        for r in rows:
            rho = r["summary_level"].get("spearman")
            if rho is not None:
                r["ceiling_check"] = agreement.check_ceiling(
                    rho, dim, ceilings, scorer_tie_probability=tie_probs[r["scorer"]])
            r["family"] = reg.get(r["scorer"]).family
            twins = [p["b"] if p["a"] == r["scorer"] else p["a"]
                     for p in redundant
                     if r["scorer"] in (p["a"], p["b"]) and p["exact"]]
            if twins:
                r["redundant_with"] = twins
        results[dim] = rows
        best = rows[0]
        print(f"  {dim:12} best: {best['scorer']:26} "
              f"rho={best['summary_level']['spearman']:+.4f} "
              f"(system-level {best['system_level']['spearman']:+.4f})")

    validation = {}
    for dim in DIMENSIONS:
        name = f"mockjudge_geval_{dim}"
        if name in mock_values:
            validation[dim] = correlation.compare(
                items, {name: mock_values[name]}, dim, n_boot=200)[0]

    payload = {
        "corpus": summary(),
        "redundant_scorer_pairs": redundant,
        "constant_scorers": constant,
        "heavily_tied_scorers": heavily_tied,
        "scorer_tie_probabilities": tie_probs,
        "provenance": prov,
        "annotation_structure": struct,
        "human_ceiling": ceilings,
        "annotator_disagreement": disagree,
        "n_bootstrap": N_BOOT,
        "scorers_evaluated": len(real),
        "run": run_result.as_dict(),
        "results": results,
        "harness_validation": {
            "backend": "MockBackend (deterministic hash, no model)",
            "why": ("Exercises the full judge path end to end without weights. "
                    "These correlations measure a hash function and are NOT "
                    "evaluation results; they exist so the pipeline is known to "
                    "work before a real backend is attached."),
            "results": validation,
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out = REPORTS / "correlation.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWritten -> {out}  ({payload['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
