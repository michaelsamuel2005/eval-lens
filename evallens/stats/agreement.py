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

A lower bound on annotator noise is an upper bound on how reliable the
three-annotator mean can be, which by the classical attenuation relation is an
upper bound on the correlation *any* automatic scorer can achieve against it:

    reliability  rho_xx = var_true / (var_true + var_err / 3)
    ceiling      max corr = sqrt(rho_xx)

Substituting the minimum admissible var_err yields a ceiling that cannot be
exceeded and is deliberately generous — the true ceiling is lower. A scorer
that appears to beat it is not brilliant; it is a bug, and `check_ceiling`
says so.

Honest limitations, in order of how much they matter:
1. Attenuation is a Pearson result. Applying it to Spearman is an
   approximation, good for ranks that are close to linearly related and
   quoted here as a guide, not a theorem.
2. The bound uses minimum-variance reconstruction, so it is loose.
3. It assumes classical measurement error: annotator noise independent of the
   true score. Real annotators are likelier to disagree on middling outputs.
"""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np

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


def ceiling(items, dimensions=DIMENSIONS) -> dict:
    """Upper bound on the correlation any automatic scorer can reach."""
    out: dict[str, dict] = {}
    for d in dimensions:
        obs = np.array([it.human[d] for it in items], dtype=float)
        var_obs = float(np.var(obs, ddof=1))
        var_err_min = float(np.mean([cell_bounds(v)["min_variance"] for v in obs]))
        # Var(mean of n) = var_err / n, so the observed variance carries at most
        # this much noise; anything left is true-score variance.
        noise_in_obs = var_err_min / N_ANNOTATORS
        var_true_max = max(var_obs - noise_in_obs, 0.0)
        rho_xx_max = var_true_max / var_obs if var_obs > 0 else 0.0
        out[d] = {
            "observed_variance": var_obs,
            "min_annotator_variance": var_err_min,
            "noise_variance_in_mean": noise_in_obs,
            "max_reliability": rho_xx_max,
            "correlation_ceiling": math.sqrt(rho_xx_max),
        }
    out["_method"] = {
        "derivation": ("min-variance reconstruction of 3-annotator integer triples "
                       "-> lower bound on annotator variance -> upper bound on the "
                       "reliability of the annotator mean -> sqrt() attenuation "
                       "bound on achievable correlation"),
        "generous": True,
        "caveat": ("Attenuation is a Pearson relation; quoting it beside Spearman "
                   "is an approximation. The bound is loose by construction, so a "
                   "scorer near it is doing very well and a scorer above it is a bug."),
    }
    return out


def check_ceiling(observed_correlation: float, dimension: str,
                  ceilings: dict) -> dict:
    c = ceilings[dimension]["correlation_ceiling"]
    return {
        "dimension": dimension,
        "observed": observed_correlation,
        "ceiling": c,
        "fraction_of_ceiling": (abs(observed_correlation) / c) if c > 0 else None,
        "exceeds_ceiling": abs(observed_correlation) > c + 1e-9,
    }
