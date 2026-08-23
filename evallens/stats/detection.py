"""
detection.py — scoring a detector the way the team deploying it would.

The hallucination literature reports AUROC. AUROC answers "if I pick one
hallucinated sentence and one clean one, how often does the detector rank them
correctly?" — a question nobody operating a system asks, and one that flatters
a detector on an imbalanced corpus. RAGTruth's test split is 8.2% positive, so
a detector can look respectable on AUROC while flagging one clean sentence for
every real catch.

What an operator asks is the pair of questions below, and they are the ones
reported here:

  * **Detection within a false-positive budget.** "If I can tolerate flagging
    1% of clean sentences, how much hallucination do I catch?" Flagging a
    correct sentence is not free — it erodes trust in the flag itself, which
    is the same cost structure as quarantining a legitimate email.
  * **Precision at a target recall.** "To catch 80%, how much noise do I
    accept?"

Calibration is reported alongside, because a score that drives an abstention
threshold has to mean what it says, not merely rank correctly. Brier is the
proper scoring rule; ECE is added because Brier conflates calibration with
sharpness and a detector can win on one while losing the other.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _clean(y, s):
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    m = np.isfinite(y) & np.isfinite(s)
    return y[m], s[m]


def recall_at_fpr(y_true, score, budget: float) -> dict:
    """Recall achievable while flagging at most `budget` of the negatives."""
    y, s = _clean(y_true, score)
    neg, pos = s[y == 0], s[y == 1]
    if neg.size == 0 or pos.size == 0:
        return {"budget": budget, "recall": None, "threshold": None}
    # The threshold that flags exactly `budget` of the negatives.
    thr = float(np.quantile(neg, 1.0 - budget))
    flagged_neg = float(np.mean(neg > thr))
    return {"budget": budget, "threshold": thr,
            "recall": float(np.mean(pos > thr)),
            "actual_fpr": flagged_neg,
            "n_pos": int(pos.size), "n_neg": int(neg.size)}


def precision_at_recall(y_true, score, target: float) -> dict:
    """Best precision available at or above a target recall."""
    y, s = _clean(y_true, score)
    if y.sum() == 0 or y.sum() == y.size:
        return {"target_recall": target, "precision": None}
    order = np.argsort(-s)
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    recall = tp / y.sum()
    precision = tp / np.maximum(tp + fp, 1)
    ok = recall >= target
    if not ok.any():
        return {"target_recall": target, "precision": None,
                "note": "target recall unreachable"}
    i = int(np.argmax(ok))
    return {"target_recall": target, "precision": float(precision[i]),
            "achieved_recall": float(recall[i]),
            "threshold": float(s[order][i])}


def calibration(y_true, prob, bins: int = 10) -> dict:
    y, p = _clean(y_true, prob)
    if y.size == 0:
        return {}
    p = np.clip(p, 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.sum():
            ece += (m.sum() / y.size) * abs(p[m].mean() - y[m].mean())
    return {"brier": brier, "ece": float(ece),
            "base_rate": float(y.mean()), "mean_score": float(p.mean())}


def full_report(y_true, score, *, fpr_budgets=(0.001, 0.01, 0.05, 0.10),
                recall_targets=(0.5, 0.8, 0.95), calibrated: bool = False) -> dict:
    y, s = _clean(y_true, score)
    if y.size == 0 or len(set(y.tolist())) < 2:
        return {"n": int(y.size), "degenerate": True}
    rep = {
        "n": int(y.size),
        "positives": int(y.sum()),
        "base_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        # The number PR-AUC must beat to mean anything on an imbalanced set:
        # a random detector scores the base rate, not 0.5.
        "pr_auc_lift_over_random": float(average_precision_score(y, s) / y.mean()),
        "recall_at_fpr": {f"{b:g}": recall_at_fpr(y, s, b) for b in fpr_budgets},
        "precision_at_recall": {f"{t:g}": precision_at_recall(y, s, t)
                                for t in recall_targets},
        "degenerate": False,
    }
    if calibrated:
        rep["calibration"] = calibration(y, s)
    return rep


def fmt(rep: dict) -> str:
    if rep.get("degenerate"):
        return "degenerate"
    r1 = rep["recall_at_fpr"]["0.01"]["recall"]
    r5 = rep["recall_at_fpr"]["0.05"]["recall"]
    p8 = rep["precision_at_recall"]["0.8"]["precision"]
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else "  -  "
    return (f"PR-AUC {rep['pr_auc']:.4f} ({rep['pr_auc_lift_over_random']:.1f}x base) | "
            f"R@1%FPR {f(r1)} | R@5%FPR {f(r5)} | P@R80 {f(p8)} | "
            f"ROC {rep['roc_auc']:.4f}")


def bootstrap_ci(y_true, score, groups, statistic="pr_auc", n_boot: int = 500,
                 alpha: float = 0.05, seed: int = 20260823) -> dict:
    """Percentile CI, resampling whole groups (here: source documents).

    Sentences inside one response are not independent observations, and
    neither are the six models' answers to the same prompt. Resampling rows
    would report an interval several times too narrow.
    """
    y, s, g = (np.asarray(a) for a in (y_true, score, groups))
    keys = np.unique(g)
    if keys.size < 3:
        return {"ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    idx = {k: np.flatnonzero(g == k) for k in keys}
    fn = {"pr_auc": average_precision_score, "roc_auc": roc_auc_score}[statistic]
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=keys.size, replace=True)
        sel = np.concatenate([idx[k] for k in pick])
        yy, ss = y[sel], s[sel]
        if len(set(yy.tolist())) < 2:
            continue
        draws.append(float(fn(yy, ss)))
    if len(draws) < 50:
        return {"ci_low": None, "ci_high": None, "n_boot": len(draws)}
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"ci_low": float(lo), "ci_high": float(hi), "n_boot": len(draws),
            "bootstrap_unit": "source document"}
