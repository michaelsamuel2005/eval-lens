"""
run_hallucination.py — the detector shoot-out, reported under a budget.

Produces `reports/hallucination.json`.

Every detector in `evallens/hallucination/detectors.py` is run over the same
20,333 sentences of the RAGTruth test split and scored the way an operator
would read it: detection within a false-positive budget, precision at a target
recall, PR-AUC against the base rate rather than against 0.5, and a
document-clustered bootstrap so the intervals are not fiction.

Three things this study is built to expose rather than to hide:

1. **Grounding detectors see the source; consistency detectors do not.** That
   is an enormous advantage and the report says so next to every row, because
   a table that ranks them together without noting it is comparing a closed-
   book student to an open-book one.
2. **Baselines that should lose.** Sentence position and sentence length are
   included. If a detector cannot beat "later sentences are likelier
   fabricated" it has demonstrated nothing, and on a corpus where models pad
   their conclusions that baseline is not a straw man.
3. **Per-type breakdown.** RAGTruth annotates four hallucination types. An
   aggregate number hides that a detector may be excellent at altered dates
   and blind to invented entities — which is the difference between a useful
   guardrail and a misleading one.

Run:  python -m evallens.studies.run_hallucination
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..data.ragtruth import LABEL_TYPES, TASK_TYPES, by_source, load, summary
from ..hallucination import detectors as det
from ..stats import detection

ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports"
N_BOOT = 400


def score_all(responses) -> dict:
    """One pass over every sentence, every detector."""
    groups = by_source(responses)
    rows = {name: [] for name in
            list(det.GROUNDING) + list(det.CONSISTENCY) + list(det.BASELINES)}
    y, src, task, types, models = [], [], [], [], []

    for r in responses:
        others = [o.text for o in groups[r.source_id] if o.id != r.id]
        n = len(r.sentences)
        for s in r.sentences:
            for name, fn in det.GROUNDING.items():
                rows[name].append(fn(s.text, r.context))
            for name, fn in det.CONSISTENCY.items():
                rows[name].append(fn(s.text, others))
            rows["baseline_position"].append(det.position_in_response(s.index, n))
            rows["baseline_length"].append(det.sentence_length(s.text))
            y.append(1.0 if s.hallucinated else 0.0)
            src.append(r.source_id)
            task.append(r.task_type)
            types.append(s.label_types)
            models.append(r.model)
    return {"scores": rows, "y": y, "source": src, "task": task,
            "label_types": types, "model": models}


def evaluate(data, n_boot: int = N_BOOT) -> list[dict]:
    y = np.asarray(data["y"])
    src = np.asarray(data["source"])
    out = []
    for name, vals in data["scores"].items():
        s = np.asarray(vals, dtype=float)
        rep = detection.full_report(y, s)
        rep["scorer"] = name
        rep["needs_source"] = name in det.GROUNDING
        rep["family"] = ("grounding" if name in det.GROUNDING else
                         "consistency" if name in det.CONSISTENCY else "baseline")
        rep.update(detection.bootstrap_ci(y, s, src, "pr_auc", n_boot=n_boot))
        out.append(rep)
    out.sort(key=lambda r: -(r.get("pr_auc") or 0))
    return out


def per_slice(data, best_names: list[str]) -> dict:
    """Where each detector works and where it does not."""
    y = np.asarray(data["y"])
    task = np.asarray(data["task"])
    types = data["label_types"]
    out: dict[str, dict] = {}
    for name in best_names:
        s = np.asarray(data["scores"][name], dtype=float)
        by_task = {}
        for t in TASK_TYPES:
            m = task == t
            if m.sum() > 50 and 0 < y[m].sum() < m.sum():
                by_task[t] = {"n": int(m.sum()), "base_rate": float(y[m].mean()),
                              "pr_auc": detection.full_report(y[m], s[m])["pr_auc"],
                              "recall_at_5pct_fpr": detection.recall_at_fpr(
                                  y[m], s[m], 0.05)["recall"]}
        # Per hallucination type: positives of that type vs all negatives.
        by_type = {}
        for lt in LABEL_TYPES:
            keep = np.array([(1.0 if lt in tt else 0.0) if tt else 0.0 for tt in types])
            mask = (keep == 1) | (y == 0)
            if keep.sum() >= 20:
                by_type[lt] = {
                    "positives": int(keep.sum()),
                    "pr_auc": detection.full_report(keep[mask], s[mask])["pr_auc"],
                    "recall_at_5pct_fpr": detection.recall_at_fpr(
                        keep[mask], s[mask], 0.05)["recall"]}
        out[name] = {"by_task_type": by_task, "by_hallucination_type": by_type}
    return out


def ensemble(data) -> dict:
    """Do a grounding and a consistency detector see different things?

    They have independent access to the truth — one reads the source, one
    reads other models — so if their errors are uncorrelated a trivial
    combination should beat both. If it does not, one of them is redundant.
    """
    y = np.asarray(data["y"])
    src = np.asarray(data["source"])

    def z(v):
        a = np.asarray(v, dtype=float)
        sd = a.std()
        return (a - a.mean()) / sd if sd > 0 else a * 0.0

    g = "grounding_local_overlap"
    c = "crossmodel_content_disagreement"
    gz, cz = z(data["scores"][g]), z(data["scores"][c])
    combo = gz + cz
    rep = detection.full_report(y, combo)
    rep.update(detection.bootstrap_ci(y, combo, src, "pr_auc", n_boot=N_BOOT))
    return {
        "members": [g, c],
        "member_correlation": float(np.corrcoef(gz, cz)[0, 1]),
        "combined": rep,
        "member_pr_auc": {g: detection.full_report(y, gz)["pr_auc"],
                          c: detection.full_report(y, cz)["pr_auc"]},
    }


def perturbation_study(responses, n: int = 400) -> dict:
    """Does the best grounding detector respond to *manufactured* ungrounding?

    Swap entities and numbers in a sentence for ones the context does not
    contain. That is a synthetic hallucination with a known ground truth, so a
    detector that does not move is not measuring grounding — the same
    controlled-intervention logic the judge study applies to length bias.
    """
    import re
    rng = np.random.default_rng(20260823)
    fn = det.max_context_overlap
    base, swapped_num, swapped_ent = [], [], []
    pool_words = ["Zurich", "Kaplan", "Verrazzano", "Ostrava", "Nakagawa"]
    for r in responses[:n]:
        for s in r.sentences:
            if s.hallucinated or len(s.text.split()) < 8:
                continue
            base.append(fn(s.text, r.context))
            swapped_num.append(fn(re.sub(r"\b\d+\b",
                                         lambda m: str(int(m.group()) + 417),
                                         s.text), r.context))
            cap = re.compile(r"\b[A-Z][a-z]{3,}\b")
            swapped_ent.append(fn(cap.sub(
                lambda m: pool_words[rng.integers(len(pool_words))], s.text, count=2),
                r.context))
            break
    if not base:
        return {}
    b = np.asarray(base)
    return {
        "n_sentences": len(base),
        "note": ("clean sentences only, so any rise is caused by the swap and "
                 "not by pre-existing hallucination"),
        "mean_score_clean": float(b.mean()),
        "mean_score_after_number_swap": float(np.mean(swapped_num)),
        "mean_score_after_entity_swap": float(np.mean(swapped_ent)),
        "fraction_increased_number_swap": float(np.mean(np.asarray(swapped_num) > b)),
        "fraction_increased_entity_swap": float(np.mean(np.asarray(swapped_ent) > b)),
    }


def main() -> None:
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)
    responses = load(split="test")
    corpus = summary(responses)
    print(f"RAGTruth test: {corpus['responses']} responses, {corpus['sentences']} "
          f"sentences, {corpus['sentence_positive_rate']:.1%} hallucinated")

    data = score_all(responses)
    print("scored; evaluating...")
    rows = evaluate(data)

    print(f"\n  {'detector':34}{'family':13}{'PR-AUC':>8}{'lift':>7}"
          f"{'R@1%':>8}{'R@5%':>8}{'ROC':>8}")
    print("  " + "-" * 86)
    for r in rows:
        r1 = r["recall_at_fpr"]["0.01"]["recall"]
        r5 = r["recall_at_fpr"]["0.05"]["recall"]
        print(f"  {r['scorer']:34}{r['family']:13}{r['pr_auc']:>8.4f}"
              f"{r['pr_auc_lift_over_random']:>7.2f}{r1:>8.3f}{r5:>8.3f}{r['roc_auc']:>8.4f}")

    best = [r["scorer"] for r in rows[:3]]
    slices = per_slice(data, best)
    ens = ensemble(data)
    print(f"\n  ensemble of {ens['members'][0]} + {ens['members'][1]}: "
          f"PR-AUC {ens['combined']['pr_auc']:.4f} "
          f"(members {list(ens['member_pr_auc'].values())[0]:.4f} / "
          f"{list(ens['member_pr_auc'].values())[1]:.4f}, "
          f"r={ens['member_correlation']:+.3f})")

    pert = perturbation_study(responses)
    if pert:
        print(f"\n  perturbation: clean {pert['mean_score_clean']:.4f} -> "
              f"number swap {pert['mean_score_after_number_swap']:.4f} "
              f"({pert['fraction_increased_number_swap']:.0%} rose), "
              f"entity swap {pert['mean_score_after_entity_swap']:.4f} "
              f"({pert['fraction_increased_entity_swap']:.0%} rose)")

    payload = {"corpus": corpus, "n_bootstrap": N_BOOT, "results": rows,
               "slices": slices, "ensemble": ens, "perturbation": pert,
               "elapsed_seconds": round(time.time() - t0, 1)}
    out = REPORTS / "hallucination.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWritten -> {out}  ({payload['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
