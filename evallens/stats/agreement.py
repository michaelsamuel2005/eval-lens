"""
agreement.py — the human ceiling, derived from what the data provably implies.

Why this module is not just `krippendorff.alpha(...)`
-----------------------------------------------------
Every judge-validation table needs a ceiling row. A judge correlating 0.50
with human ratings sounds mediocre until you learn the humans correlate 0.55
with each other, at which point it sounds close to saturated. Without the
ceiling, the judge number is uninterpretable.

The conventional ceiling is inter-annotator agreement, which needs per-
annotator scores. SummEval distributes those separately and they are not
retrievable in this build environment; both available copies carry the expert
scores already averaged over three annotators. The lazy options were to skip
the ceiling or to quote someone else's number for a different subset. Both are
worse than deriving what these numbers actually permit.

What the averaging structure gives away
---------------------------------------
Every value is k/3 for integer k, on a 1-5 integer scale (verified in
`verify_structure`). So each observed average constrains the multiset of three
annotator scores that produced it. From that:

* If the average is not an integer, the annotators **provably disagreed**.
  That is a hard lower bound on the disagreement rate — no assumptions.
* Among all integer triples consistent with an observed average, the one with
  the smallest variance gives a **lower bound on the annotator variance** for
  that cell.

Two bounds, and the smaller one is what binds
----------------------------------------------
**1. Attenuation.** A lower bound on annotator noise is an upper bound on the
reliability of the three-annotator mean, which by the classical attenuation
relation bounds the correlation an automatic scorer can achieve with the
*true* score:

    reliability  rho_xx = var_true / (var_true + var_err / 3)
    bound        sqrt(rho_xx)

**2. Ties.** This one turned out to matter far more, and missing it was the
most serious error in an earlier version of this analysis. Where a dimension
is saturated — 81.6% of SummEval consistency cells are exactly 5.0 — the
attenuation bound goes *up*, because unanimous cells are consistent with zero
annotator variance. That is precisely backwards as a description of how well a
scorer can do: a target with massive ties is *harder* to rank against, not
easier. Spearman between a heavily-tied target and any tie-free scorer has a
hard ceiling below 1, computed exactly by `rank_bound()`: rank the items by
the target, breaking ties in any fixed order, and correlate that oracle
ordering back against the tied mid-ranks.

`ceiling()` reports both and takes the minimum. On consistency the tie bound
is 0.68 against an attenuation bound of 0.99 — so the honest denominator is
the tie bound, and the earlier version overstated how much headroom automatic
metrics were leaving on the table.

What the bound does and does not license
-----------------------------------------
It bounds correlation with the **true** score, under classical measurement
error. It is *not* a bound on correlation with the observed annotator mean,
which is what this study actually computes — a scorer that partly reproduces
the annotators' own noise can legitimately exceed it, and a scorer that simply
*is* the human mean reaches 1.0. So exceeding it means one of: label leakage,
noise-correlated error, or a bug. It does not mean "impossible", and
`check_ceiling` says exactly that rather than crying foul.

Honest limitations, in order of how much they matter:
0. **The tie bound applies to tie-free scorers only.** A scorer with its own
   ties can reproduce the target's tie structure and reach 1.0 — verified by
   brute force. Continuous scorers are covered; near-binary ones are not, and
   `ceiling()` marks which is which so a `fraction_of_ceiling` is never quoted
   against a bound that does not constrain the scorer it is stamped on.
1. The bound is on correlation with the true score, not the observed mean
   (above). This is the one that most changes how the number should be read.
2. Attenuation is a Pearson result. Applying it to Spearman is an
   approximation, quoted as a guide, not a theorem.
3. Minimum-variance reconstruction makes the attenuation bound loose, even
   after the ddof correction below.
4. It assumes annotator noise independent of the true score. Real annotators
   are likelier to disagree on middling outputs.
"""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np
from scipy import stats

from ..data.summeval import DIMENSIONS

SCALE_LO, SCALE_HI, N_ANNOTATORS = 1, 5, 3


def verify_structure(items, dimensions=DIMENSIONS) -> dict:
    """Confirm every score really is a mean of N integers on the stated scale."""
    bad, total, distinct = [], 0, set()
    for it in items:
        for d in dimensions:
            v = it.human[d]
            total += 1
            distinct.add(round(v, 6))
            k = v * N_ANNOTATORS
            if abs(k - round(k)) > 1e-9 or not (SCALE_LO <= v <= SCALE_HI):
                bad.append((it.doc_id, it.system_id, d, v))
    return {
        "cells": total,
        "distinct_values": len(distinct),
        "inconsistent_cells": len(bad),
        "examples": bad[:5],
        "assumed_annotators": N_ANNOTATORS,
        "assumed_scale": [SCALE_LO, SCALE_HI],
        "structure_confirmed": not bad,
    }


@lru_cache(maxsize=None)
def _triples(total: int) -> tuple[tuple[int, int, int], ...]:
    """All non-decreasing integer triples on the scale summing to `total`."""
    return tuple(t for t in combinations_with_replacement(
        range(SCALE_LO, SCALE_HI + 1), N_ANNOTATORS) if sum(t) == total)


# A triple's population variance (ddof=0) understates its sample variance
# (ddof=1) by exactly (n-1)/n = 2/3 for n=3. The attenuation relation is stated
# in terms of the error variance sigma^2_e, which the sample variance estimates,
# so the reconstruction's population variance must be scaled up by 3/2 before
# it is used as a lower bound on sigma^2_e. Omitting this understated annotator
# noise by a third and inflated every ceiling.
DDOF_CORRECTION = N_ANNOTATORS / (N_ANNOTATORS - 1)      # 3/2


def cell_bounds(mean_score: float) -> dict:
    """What the three annotators must, might and cannot have done."""
    total = int(round(mean_score * N_ANNOTATORS))
    ts = _triples(total)
    if not ts:
        return {"feasible": False}
    variances = [float(np.var(t)) for t in ts]      # population variance
    ranges = [max(t) - min(t) for t in ts]
    return {
        "feasible": True,
        "n_consistent_triples": len(ts),
        "unanimous_possible": any(r == 0 for r in ranges),
        "min_variance": min(variances),
        "max_variance": max(variances),
        "min_range": min(ranges),
    }


def disagreement(items, dimensions=DIMENSIONS) -> dict:
    """Provable annotator disagreement, per dimension and overall."""
    out: dict[str, dict] = {}
    for d in dimensions:
        cells = [cell_bounds(it.human[d]) for it in items]
        provable = [c for c in cells if not c["unanimous_possible"]]
        out[d] = {
            "cells": len(cells),
            "provably_disagreed": len(provable),
            "provable_disagreement_rate": len(provable) / len(cells),
            "mean_min_annotator_variance": float(np.mean([c["min_variance"] for c in cells])),
            "mean_min_annotator_sd": float(np.mean([math.sqrt(c["min_variance"])
                                                    for c in cells])),
        }
    allcells = sum(v["cells"] for v in out.values())
    allprov = sum(v["provably_disagreed"] for v in out.values())
    out["_overall"] = {
        "cells": allcells,
        "provably_disagreed": allprov,
        "provable_disagreement_rate": allprov / allcells if allcells else 0.0,
        "note": ("A lower bound. A cell whose mean is an integer may still hide "
                 "disagreement — (2,3,4) also averages to 3 — so the true rate "
                 "is higher than this."),
    }
    return out


def rank_bound(values) -> dict:
    """Highest Spearman a *tie-free* scorer can reach against a tied target.

    Spearman is Pearson over ranks. The target's ties become shared mid-ranks;
    a continuous scorer has none. The best such scorer orders the items exactly
    as the target does, so the bound is obtained by correlating the target's
    mid-ranks against 1..n laid out in target order. Ties inside a group are
    interchangeable and do not affect the result.

    This is the bound that actually binds on a saturated dimension, and it
    moves in the right direction: more ties, lower ceiling.

    Scope: tie-free scorers. A scorer carrying its own ties is not bounded by
    this at all — in the limit it reproduces the target exactly and reaches 1.
    """
    v = np.asarray(values, dtype=float)
    n = v.size
    if n < 3:
        return {"rank_ceiling": None, "n": int(n)}
    mid = stats.rankdata(v, method="average")
    order = np.argsort(mid, kind="stable")
    oracle = np.empty(n, dtype=float)
    oracle[order] = np.arange(1, n + 1, dtype=float)
    _, counts = np.unique(v, return_counts=True)
    p = counts / counts.sum()
    return {
        "rank_ceiling": float(stats.pearsonr(mid, oracle).statistic),
        "distinct_values": int(len(counts)),
        "tie_probability": float(np.sum(p ** 2)),
        "largest_tie_group_fraction": float(counts.max() / counts.sum()),
        "n": int(n),
    }


def ceiling(items, dimensions=DIMENSIONS) -> dict:
    """Upper bound on the correlation a tie-free automatic scorer can reach.

    Two independent bounds; the effective ceiling is whichever is tighter.
    """
    out: dict[str, dict] = {}
    for d in dimensions:
        obs = np.array([it.human[d] for it in items], dtype=float)
        var_obs = float(np.var(obs, ddof=1))
        var_err_min = DDOF_CORRECTION * float(
            np.mean([cell_bounds(v)["min_variance"] for v in obs]))
        # Var(mean of n) = var_err / n, so the observed variance carries at most
        # this much noise; anything left is true-score variance.
        noise_in_obs = var_err_min / N_ANNOTATORS
        var_true_max = max(var_obs - noise_in_obs, 0.0)
        rho_xx_max = var_true_max / var_obs if var_obs > 0 else 0.0
        atten = math.sqrt(rho_xx_max)
        rb = rank_bound(obs)
        eff = min(atten, rb["rank_ceiling"]) if rb["rank_ceiling"] is not None else atten
        out[d] = {
            "observed_variance": var_obs,
            "min_annotator_variance": var_err_min,
            "noise_variance_in_mean": noise_in_obs,
            "max_reliability": rho_xx_max,
            "attenuation_ceiling": atten,
            "tie_rank_ceiling": rb["rank_ceiling"],
            "tie_diagnostics": rb,
            "correlation_ceiling": eff,
            "binding_bound": "ties" if eff < atten - 1e-12 else "attenuation",
        }
    out["_method"] = {
        "attenuation": ("min-variance reconstruction of 3-annotator integer triples, "
                        "scaled by 3/2 to convert population to sample variance "
                        "-> lower bound on annotator variance -> upper bound on the "
                        "reliability of the annotator mean -> sqrt() bound"),
        "ties": ("exact maximum Spearman between the tied human mid-ranks and any "
                 "tie-free scorer; binds wherever the dimension is saturated"),
        "effective": "min(attenuation, ties)",
        "bounds_correlation_with": "the true score, not the observed annotator mean",
        "caveat": ("Exceeding this is not impossible: a scorer that reproduces part "
                   "of the annotators' own noise, or that has seen the labels, can "
                   "go higher. Exceeding it means leakage, noise-correlated error, "
                   "or a bug — it does not mean the arithmetic is wrong."),
    }
    return out


def tie_probability(values) -> float:
    """P(two randomly drawn items share a score). 0 for a fully continuous scorer."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return 1.0
    _, counts = np.unique(np.round(v, 12), return_counts=True)
    p = counts / counts.sum()
    return float(np.sum(p ** 2))


def check_ceiling(observed_correlation: float, dimension: str,
                  ceilings: dict, scorer_tie_probability: float | None = None) -> dict:
    c = ceilings[dimension]["correlation_ceiling"]
    binding = ceilings[dimension].get("binding_bound")
    # The tie bound only constrains a scorer that is itself tie-free. Say so on
    # the row rather than stamping a fraction that does not mean what it looks
    # like it means.
    applies = not (binding == "ties" and (scorer_tie_probability or 0.0) > 0.05)
    return {
        "dimension": dimension,
        "observed": observed_correlation,
        "ceiling": c,
        "binding_bound": binding,
        "scorer_tie_probability": scorer_tie_probability,
        "bound_applies": applies,
        "fraction_of_ceiling": ((abs(observed_correlation) / c)
                                if (c > 0 and applies) else None),
        "exceeds_ceiling": bool(applies and abs(observed_correlation) > c + 1e-9),
        "interpretation": ("above the bound implies label leakage, error correlated "
                           "with annotator noise, or a bug — not impossibility; the "
                           "tie bound constrains tie-free scorers only"),
    }
