"""
correlation.py — how well does a scorer track human judgment, and how sure are we?

Three decisions here matter more than the code.

**Rank, not value.** An evaluation metric is used to order things: which system
is better, which output to ship, which checkpoint regressed. Pearson asks
whether the metric is a linear function of human ratings, which nobody needs.
Spearman and Kendall tau-b ask whether it orders things the way humans do,
which is the actual job. Tau-b is reported alongside rho because SummEval
ratings are averages of a 1-5 integer scale and therefore full of ties, and
tau-b is the variant that handles ties correctly.

**Summary-level and system-level are different questions.** Summary-level
correlation (over all 1,600 outputs) asks "can this metric tell a good summary
from a bad one?". System-level correlation (over 16 system means) asks "can it
rank the systems?" — which is what a leaderboard does, and it is almost always
higher, because averaging cancels noise. Reporting one without the other is
how automatic metrics come to look better than they are. Both are computed.

**Confidence intervals, by bootstrap, resampling the right unit.** A single
correlation coefficient on 1,600 items looks precise and is not. The bootstrap
resamples *documents*, not items, because the 16 summaries of one document are
not independent observations — they summarise the same text, and treating them
as independent understates the interval.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _clean(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def coefficients(x, y) -> dict:
    x, y = _clean(x, y)
    n = len(x)
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {"n": int(n), "spearman": None, "kendall_tau_b": None,
                "pearson": None, "degenerate": True}
    sp = stats.spearmanr(x, y)
    kt = stats.kendalltau(x, y, variant="b")
    pe = stats.pearsonr(x, y)
    return {
        "n": int(n),
        "spearman": float(sp.statistic), "spearman_p": float(sp.pvalue),
        "kendall_tau_b": float(kt.statistic), "kendall_p": float(kt.pvalue),
        "pearson": float(pe.statistic),
        "degenerate": False,
    }


def bootstrap_ci(groups: dict[str, tuple[list[float], list[float]]],
                 statistic: str = "spearman", n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 20260823) -> dict:
    """Percentile CI, resampling whole documents (the cluster) with replacement.

    `groups` maps a cluster id (here, a document id) to the (scorer, human)
    value pairs belonging to it. Resampling clusters rather than rows is what
    keeps the interval honest when observations within a cluster are dependent.
    """
    rng = np.random.default_rng(seed)
    keys = list(groups)
    if len(keys) < 3:
        return {"ci_low": None, "ci_high": None, "n_boot": 0,
                "note": "too few clusters to bootstrap"}

    fn = {"spearman": lambda a, b: stats.spearmanr(a, b).statistic,
          "kendall_tau_b": lambda a, b: stats.kendalltau(a, b, variant="b").statistic,
          "pearson": lambda a, b: stats.pearsonr(a, b).statistic}[statistic]

    draws = []
    idx = np.arange(len(keys))
    for _ in range(n_boot):
        pick = rng.choice(idx, size=len(keys), replace=True)
        xs: list[float] = []
        ys: list[float] = []
        for p in pick:
            gx, gy = groups[keys[p]]
            xs.extend(gx)
            ys.extend(gy)
        a, b = _clean(xs, ys)
        if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
            continue
        v = fn(a, b)
        if np.isfinite(v):
            draws.append(v)
    if len(draws) < 100:
        return {"ci_low": None, "ci_high": None, "n_boot": len(draws),
                "note": "insufficient non-degenerate bootstrap draws"}
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"ci_low": float(lo), "ci_high": float(hi),
            "n_boot": len(draws), "bootstrap_unit": "document"}


def summary_level(scores: list[float], human: list[float],
                  doc_ids: list[str], n_boot: int = 2000) -> dict:
    """Correlation over individual outputs, with a document-clustered CI."""
    out = coefficients(scores, human)
    if out.get("degenerate"):
        return out
    groups: dict[str, tuple[list[float], list[float]]] = {}
    for s, h, d in zip(scores, human, doc_ids):
        if np.isfinite(s) and np.isfinite(h):
            groups.setdefault(d, ([], []))
            groups[d][0].append(s)
            groups[d][1].append(h)
    out.update(bootstrap_ci(groups, "spearman", n_boot=n_boot))
    out["level"] = "summary"
    return out


def system_level(scores: list[float], human: list[float],
                 system_ids: list[str]) -> dict:
    """Correlation over per-system means — the leaderboard question."""
    agg: dict[str, tuple[list[float], list[float]]] = {}
    for s, h, sysid in zip(scores, human, system_ids):
        if np.isfinite(s) and np.isfinite(h):
            agg.setdefault(sysid, ([], []))
            agg[sysid][0].append(s)
            agg[sysid][1].append(h)
    xs = [float(np.mean(v[0])) for v in agg.values()]
    ys = [float(np.mean(v[1])) for v in agg.values()]
    out = coefficients(xs, ys)
    out["level"] = "system"
    out["n_systems"] = len(agg)
    return out


def compare(items, scorer_values: dict[str, list[float | None]],
            dimension: str, n_boot: int = 2000) -> list[dict]:
    """Rank every scorer against one human dimension, both levels."""
    human = [it.human[dimension] for it in items]
    docs = [it.doc_id for it in items]
    systems = [it.system_id for it in items]

    rows = []
    for name, raw in scorer_values.items():
        vals = [np.nan if v is None else float(v) for v in raw]
        n_missing = sum(1 for v in vals if not np.isfinite(v))
        row = {"scorer": name, "dimension": dimension, "n_missing": n_missing}
        row["summary_level"] = summary_level(vals, human, docs, n_boot=n_boot)
        row["system_level"] = system_level(vals, human, systems)
        rows.append(row)

    rows.sort(key=lambda r: -abs(r["summary_level"].get("spearman") or 0.0))
    return rows
