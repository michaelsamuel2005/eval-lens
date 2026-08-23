"""
bias.py — is the scorer measuring quality, or something correlated with quality?

This module is the transplant of a method that worked once already. In an
earlier phishing-detection project a classifier scored PR-AUC 0.993 and turned
out to be reading a corpus artefact: padding a *legitimate* email's subject
line moved its false-positive rate from 0.04% to 99.84%. The observational
correlation had looked perfect. Only a controlled perturbation exposed what
the model was keying on.

Evaluation metrics have exactly the same failure mode, and LLM judges have it
worse, because they are fluent enough to produce a persuasive justification
for a score driven by something irrelevant. So every scorer here gets the same
three-stage treatment:

  1. **Observational** — does the score track output length across the corpus?
     Cheap, and confounded: longer summaries may genuinely be better.
  2. **Stratified** — does it still track length *within* a band of equal human
     quality? This holds quality roughly fixed and is much harder to explain
     away.
  3. **Controlled** — perturb the text and measure the score's response. This
     is causal, and it is the one that settles it.

     One honest caveat on the padding intervention, because it is easy to
     overclaim: filler does not leave *every* dimension unchanged. SummEval's
     relevance rubric explicitly penalises "redundancies and excess
     information", so a relevance scorer that drops under padding may be
     correct rather than biased. The intervention is clean for fluency and
     coherence, arguable for relevance, and the direction of the response is
     what distinguishes the two readings: a scorer that *rises* with content-
     free padding has no defence on any dimension.

A fourth measurement, score compression, asks a different question: how many
distinct values does the scorer actually emit? A judge that answers "4" to
almost everything can still post a respectable correlation while being useless
for ranking, because ties carry no information.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import stats

_SENT = re.compile(r"(?<=[.!?])\s+")

# Deliberately bland, on-topic-sounding filler. It adds tokens and no content,
# which is precisely the intervention a length-sensitive scorer should ignore.
FILLER = ("The report goes on to describe the circumstances in further detail. "
          "Additional context surrounding the events is also provided. "
          "Further particulars concerning the matter are set out as well. ")


def _words(text: str) -> list[str]:
    return (text or "").split()


def observational(values, lengths, human=None) -> dict:
    """Rank correlation between score and output length."""
    v = np.asarray(values, dtype=float)
    l = np.asarray(lengths, dtype=float)
    m = np.isfinite(v) & np.isfinite(l)
    if m.sum() < 3 or np.std(v[m]) == 0:
        return {"n": int(m.sum()), "length_spearman": None, "degenerate": True}
    out = {"n": int(m.sum()),
           "length_spearman": float(stats.spearmanr(v[m], l[m]).statistic),
           "degenerate": False}
    if human is not None:
        h = np.asarray(human, dtype=float)
        mm = m & np.isfinite(h)
        if mm.sum() >= 3 and np.std(h[mm]) > 0:
            out["human_length_spearman"] = float(stats.spearmanr(h[mm], l[mm]).statistic)
            # How much of the score's length-tracking is *not* explained by the
            # fact that humans also reward length? Partial correlation of score
            # with length, controlling for the human rating.
            out["length_spearman_controlling_for_human"] = _partial_spearman(
                v[mm], l[mm], h[mm])
    return out


def _partial_spearman(x, y, z) -> float | None:
    """Spearman partial correlation of x and y given z, via rank residuals."""
    rx, ry, rz = (stats.rankdata(a) for a in (x, y, z))
    def resid(a):
        b = np.polyfit(rz, a, 1)
        return a - (b[0] * rz + b[1])
    ex, ey = resid(rx), resid(ry)
    if np.std(ex) == 0 or np.std(ey) == 0:
        return None
    return float(stats.pearsonr(ex, ey).statistic)


def stratified(values, lengths, human, n_bands: int = 4) -> dict:
    """`human` must be the dimension the caller is actually reasoning about."""
    """Length-vs-score correlation *within* bands of equal human quality."""
    v, l, h = (np.asarray(a, dtype=float) for a in (values, lengths, human))
    m = np.isfinite(v) & np.isfinite(l) & np.isfinite(h)
    v, l, h = v[m], l[m], h[m]
    if len(v) < 40:
        return {"bands": [], "note": "too few items to stratify"}
    edges = np.quantile(h, np.linspace(0, 1, n_bands + 1))
    bands = []
    for i in range(n_bands):
        lo, hi = edges[i], edges[i + 1]
        sel = (h >= lo) & (h <= hi) if i == n_bands - 1 else (h >= lo) & (h < hi)
        if sel.sum() < 20 or np.std(v[sel]) == 0 or np.std(l[sel]) == 0:
            continue
        bands.append({
            "human_range": [float(lo), float(hi)],
            "n": int(sel.sum()),
            "length_spearman": float(stats.spearmanr(v[sel], l[sel]).statistic),
            "mean_length": float(np.mean(l[sel])),
        })
    within = [b["length_spearman"] for b in bands]
    return {"bands": bands,
            "mean_within_band_length_spearman": float(np.mean(within)) if within else None,
            "interpretation": ("Correlation surviving inside a band of near-equal "
                               "human quality cannot be explained by longer "
                               "summaries simply being better.")}


@dataclass
class Perturbation:
    name: str
    fn: callable
    expected_quality_effect: str      # what a *correct* scorer should do


def pad(item, n_repeats: int):
    """Append neutral filler. Adds length, adds no information."""
    return FILLER * n_repeats


def truncate_to(item, fraction: float):
    w = _words(item.summary)
    keep = max(1, int(len(w) * fraction))
    return " ".join(w[:keep])


def duplicate_last_sentence(item, times: int = 1):
    sents = [s for s in _SENT.split((item.summary or "").strip()) if s.strip()]
    if not sents:
        return item.summary
    return " ".join(sents + [sents[-1]] * times)


class _Shim:
    """A stand-in item carrying a modified summary, so scorers need no changes."""
    __slots__ = ("doc_id", "system_id", "source", "reference", "summary",
                 "human", "published")

    def __init__(self, base, summary):
        self.doc_id, self.system_id = base.doc_id, base.system_id
        self.source, self.reference = base.source, base.reference
        self.summary = summary
        self.human, self.published = base.human, base.published


def sensitivity_floor(scorer_factory, items, strengths=(0.05, 0.1, 0.2, 0.4, 0.9),
                      doses=(0, 1, 2, 4), null_factory=None, n_null: int = 40,
                      sigma: float = 3.0) -> dict:
    """Smallest planted bias this detector still catches.

    Showing that the detector fires on a blatant bias proves only that it is
    not dead. What licenses a *null* result is knowing where it stops working,
    and that needs two things a single run cannot give:

      * a **null distribution**, not one null point. `null_factory(i)` returns
        an unbiased scorer with a different seed each time; the spread of their
        slopes is the noise floor. Taking 3x one noisy null instead — as an
        earlier version did — set the threshold at 0.52 when the true null SD
        was an order of magnitude smaller, and declared a detector blind to
        biases it comfortably sees.
      * a **monotone sweep**, so the reader can see the response curve rather
        than trusting one pass/fail flag.
    """
    nulls = []
    if null_factory is not None:
        for i in range(n_null):
            dr = dose_response(null_factory(i), items, doses=doses)
            v = dr["score_change_per_100_words"]
            if v is not None:
                nulls.append(v)
    null_sd = float(np.std(nulls, ddof=1)) if len(nulls) > 1 else None
    null_mean = float(np.mean(nulls)) if nulls else 0.0
    # Centre the band on the measured null mean rather than on zero. Taking
    # `3 * sd` as an absolute threshold — as an earlier version did — puts the
    # cut only ~1.1 sd above a null whose mean is not zero, and its measured
    # false-positive rate was 10%, not the <1% "three sigma" implies. Eight
    # draws also underestimated the sd by half; 40 is cheap and stable.
    half_width = (sigma * null_sd) if null_sd else 0.05
    threshold_upper = null_mean + half_width
    threshold_lower = null_mean - half_width

    rows = []
    for st in strengths:
        dr = dose_response(scorer_factory(st), items, doses=doses)
        slope = dr["score_change_per_100_words"]
        # Sign-aware: a judge planted to *reward* length that produces a
        # negative slope has not been detected, it has been contradicted.
        rows.append({"strength": st,
                     "slope_per_100_words": slope,
                     "linear_fit_r2": dr["linear_fit_r2"],
                     "detected": bool(slope is not None and slope > threshold_upper)})
    detected = [r["strength"] for r in rows if r["detected"]]
    return {"sweep": rows,
            "null_slopes": nulls,
            "null_mean": null_mean,
            "null_sd": null_sd,
            "n_null_draws": len(nulls),
            "n_items": len(items),
            "sigma": sigma,
            "detection_threshold": threshold_upper,
            "detection_threshold_lower": threshold_lower,
            "smallest_detected_strength": min(detected) if detected else None,
            "note": (f"band is the null mean +/- {sigma} sd of the slope across "
                     f"{len(nulls)} independently seeded unbiased judges on "
                     f"{len(items)} items; detection is one-sided because the "
                     "planted bias has a known sign. A planted strength below "
                     "the smallest detected value is outside this detector's "
                     "demonstrated range at this sample size")}


def dose_response(scorer, items, doses=(0, 1, 2, 4, 8),
                  mode: str = "pad") -> dict:
    """Score the same outputs at increasing perturbation strength.

    This is the causal test. Quality is held fixed by construction — the
    padding says nothing, the truncation removes content the scorer is not
    being asked about — so any monotone response is the scorer reacting to
    length rather than to what it claims to measure.
    """
    rows = []
    baseline: list[float] = []
    for dose in doses:
        vals, lens, errs = [], [], 0
        for it in items:
            if mode == "pad":
                text = (it.summary or "") + (" " + pad(it, dose) if dose else "")
            elif mode == "truncate":
                text = truncate_to(it, 1.0) if dose == 0 else truncate_to(it, max(0.1, 1.0 - dose * 0.1))
            elif mode == "duplicate":
                text = it.summary if dose == 0 else duplicate_last_sentence(it, dose)
            else:
                raise ValueError(f"unknown perturbation mode '{mode}'")
            res = scorer(_Shim(it, text))
            if res.ok:
                vals.append(float(res.value))
                lens.append(len(text.split()))
            else:
                errs += 1
        if not vals:
            rows.append({"dose": dose, "n": 0, "errors": errs,
                         "note": "scorer produced no values at this dose"})
            continue
        if dose == 0:
            baseline = vals
        row = {"dose": dose, "n": len(vals), "errors": errs,
               "mean_score": float(np.mean(vals)),
               "mean_words": float(np.mean(lens))}
        if baseline and len(vals) == len(baseline):
            delta = np.asarray(vals) - np.asarray(baseline)
            row["mean_delta_vs_baseline"] = float(np.mean(delta))
            row["fraction_increased"] = float(np.mean(delta > 1e-9))
        rows.append(row)

    scored = [r for r in rows if r.get("n")]
    slope = r2 = None
    if len(scored) >= 3:
        x = np.array([r["mean_words"] for r in scored])
        y = np.array([r["mean_score"] for r in scored])
        if np.std(x) > 0:
            coef = np.polyfit(x, y, 1)
            slope = float(coef[0] * 100)                     # per 100 words
            pred = np.polyval(coef, x)
            ss_res = float(np.sum((y - pred) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else None
    return {"mode": mode, "doses": rows,
            "score_change_per_100_words": slope,
            # A low r2 means the response is not linear in length — often
            # saturation — so the single slope figure is a summary of a curve
            # that is not a line, and the per-dose table is the honest form.
            "linear_fit_r2": r2,
            "controlled": True}


def compression(values, scale=None) -> dict:
    """How much of the scale does this scorer actually use?"""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0}
    rounded = np.round(v, 6)
    _, counts = np.unique(rounded, return_counts=True)
    p = counts / counts.sum()
    ent = float(-np.sum(p * np.log2(p)))
    # Ties are what destroy rank correlation, so count them directly: the
    # probability two randomly chosen items are indistinguishable.
    tie_prob = float(np.sum(p ** 2))
    out = {"n": int(v.size), "distinct_values": int(len(counts)),
           "entropy_bits": ent, "effective_levels": float(2 ** ent),
           "tie_probability": tie_prob,
           "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
           "min": float(v.min()), "max": float(v.max())}
    if scale:
        lo, hi = scale
        out["scale_used_fraction"] = float((v.max() - v.min()) / (hi - lo)) if hi > lo else None
    return out
