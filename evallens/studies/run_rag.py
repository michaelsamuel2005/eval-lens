"""
run_rag.py — the retrieval-degradation curve, and the guardrail it supports.

Produces `reports/rag.json`.

Part 1 measures the retriever itself: how often does TF-IDF over 450 passages
return the passage the model was actually given?

Part 2 re-runs grounding detection under six retrieval regimes, from oracle
context down to none. This is the number the detector study could not give,
because it assumed perfect retrieval throughout — and a groundedness check run
against the wrong passage does not merely lose power, it can invert.

Part 3 turns the best available detector into a flag-or-abstain guardrail and
reports the coverage/risk trade at a chosen false-positive budget.

Run:  python -m evallens.studies.run_rag
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..data.ragtruth import load
from ..hallucination import detectors as det
from ..hallucination.rag import AbstainGuardrail, TfidfRetriever, build_context
from ..stats import detection

ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports"
MODES = ("oracle", "topk", "top1", "topk_no_gold", "random", "empty")
DETECTOR = ("grounding_local_overlap", det.max_context_overlap)


def main() -> None:
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)
    responses = load(split="test")

    # One passage per source; the retriever never sees the responses.
    seen, ids, docs, prompts = set(), [], [], {}
    for r in responses:
        if r.source_id not in seen:
            seen.add(r.source_id)
            ids.append(r.source_id)
            docs.append(r.context)
            prompts[r.source_id] = r.prompt
    retriever = TfidfRetriever(ids, docs)
    print(f"retriever over {len(ids)} passages")

    hits1 = hits3 = hits5 = 0
    for sid in ids:
        got = [d for d, _ in retriever.search(prompts[sid], k=5)]
        hits1 += got[0] == sid
        hits3 += sid in got[:3]
        hits5 += sid in got[:5]
    # RAGTruth prompts embed the passage verbatim ("Summarize the following
    # news: <passage>"), so retrieving by prompt is near-trivial and recall@1
    # is ~1.0. That is a property of the corpus, not a result about retrieval,
    # and it is measured rather than assumed so the caveat is checkable. It is
    # also why the degradation ladder below corrupts retrieval deliberately
    # instead of relying on a weak retriever to do it.
    embedded = sum(1 for sid in ids
                   if retriever.text(sid)[:200] and retriever.text(sid)[:200] in prompts[sid])
    retrieval = {"n_queries": len(ids),
                 "recall_at_1": hits1 / len(ids),
                 "recall_at_3": hits3 / len(ids),
                 "recall_at_5": hits5 / len(ids),
                 "prompts_embedding_the_passage_verbatim": embedded / len(ids),
                 "caveat": ("the retrieval task is trivial on this corpus because "
                            "the query contains the document; the degradation "
                            "curve, not the retriever, is the object of study")}
    print(f"  retrieval recall@1 {retrieval['recall_at_1']:.3f} | "
          f"@3 {retrieval['recall_at_3']:.3f} | @5 {retrieval['recall_at_5']:.3f}")

    name, fn = DETECTOR
    rng = np.random.default_rng(20260823)
    y = [1.0 if s.hallucinated else 0.0 for r in responses for s in r.sentences]
    src = [r.source_id for r in responses for s in r.sentences]
    y = np.asarray(y)

    print(f"\n  grounding detection under each retrieval regime ({name}):")
    print(f"  {'regime':16}{'PR-AUC':>9}{'lift':>7}{'R@5%FPR':>10}{'ROC':>8}")
    print("  " + "-" * 50)
    curve = {}
    for mode in MODES:
        ctx_cache = {sid: build_context(retriever, prompts[sid], sid, mode, rng=rng)
                     for sid in ids}
        scores = np.asarray([fn(s.text, ctx_cache[r.source_id])
                             for r in responses for s in r.sentences])
        rep = detection.full_report(y, scores)
        rep.update(detection.bootstrap_ci(y, scores, np.asarray(src), "pr_auc",
                                          n_boot=200))
        curve[mode] = rep
        r5 = rep["recall_at_fpr"]["0.05"]["recall"]
        print(f"  {mode:16}{rep['pr_auc']:>9.4f}{rep['pr_auc_lift_over_random']:>7.2f}"
              f"{r5:>10.3f}{rep['roc_auc']:>8.4f}")

    oracle, degraded = curve["oracle"]["pr_auc"], curve["topk_no_gold"]["pr_auc"]
    floor = curve["empty"]["pr_auc"]
    retained = ((degraded - floor) / (oracle - floor)) if oracle > floor else None
    print(f"\n  with the gold passage removed from retrieval, the check retains "
          f"{retained:.1%} of the signal it had with oracle context"
          if retained is not None else "")

    # Guardrail, thresholded on the oracle-context scores at a 5% FP budget.
    ctx = {sid: retriever.text(sid) for sid in ids}
    scores = np.asarray([fn(s.text, ctx[r.source_id])
                         for r in responses for s in r.sentences])
    flag = detection.recall_at_fpr(y, scores, 0.05)["threshold"]
    withhold = detection.recall_at_fpr(y, scores, 0.01)["threshold"]
    g = AbstainGuardrail(flag, withhold).evaluate(y, scores)
    print(f"\n  guardrail: delivers {g['delivered_coverage']:.1%} of sentences, "
          f"{g['hallucination_reaching_the_user']:.1%} of hallucinations still reach "
          f"the user, risk reduction {g['risk_reduction']:.1%}")

    payload = {"retriever": {"method": "TF-IDF cosine, word 1-2 grams",
                             "passages": len(ids), **retrieval},
               "detector": name,
               "degradation_curve": curve,
               "signal_retained_without_gold_passage": retained,
               "guardrail": g,
               "elapsed_seconds": round(time.time() - t0, 1)}
    out = REPORTS / "rag.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWritten -> {out}  ({payload['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
