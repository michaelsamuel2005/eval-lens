"""
run_taxonomy.py — discover the error taxonomy, then grade it.

Produces `reports/taxonomy.json`. Clusters the hallucinated sentences of the
RAGTruth test split without their labels, then scores the result against the
four hallucination types the annotators assigned — purity, ARI and NMI, each
against the baseline a lazy method would achieve.

Run:  python -m evallens.studies.run_taxonomy
"""

from __future__ import annotations

from ..repro import environment, pin_threads

pin_threads(1)          # before numpy: see evallens/repro.py for why

import json
import time
from pathlib import Path

import numpy as np

from ..data.ragtruth import load
from ..hallucination import taxonomy as tx

ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports"


def main() -> None:
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)
    responses = load(split="test")

    texts, truth, tasks = [], [], []
    for r in responses:
        for s in r.sentences:
            if s.hallucinated and s.label_types and len(s.text.split()) >= 5:
                texts.append(s.text)
                truth.append(s.label_types[0])       # primary annotated type
                tasks.append(r.task_type)
    print(f"clustering {len(texts)} hallucinated sentences with annotated types")

    X, _ = tx.lsa_embed(texts)
    print(f"  LSA representation: {X.shape[1]} components")

    sweep = tx.choose_k(X)
    print(f"  silhouette sweep: " +
          ", ".join(f"k={r['k']}:{r['silhouette']:.3f}" for r in sweep["sweep"]))

    results = {}
    for k in (4, sweep["best_k"]):
        if k is None or k in results:
            continue
        labels, _ = tx.cluster(X, k)
        p = tx.purity(labels, truth)
        p["labels"] = tx.label_clusters(texts, labels)
        # Does the discovered structure track the task instead of the error type?
        p["purity_against_task_type"] = tx.purity(labels, tasks)["overall_purity"]
        results[k] = p
        print(f"\n  k={k}: purity {p['overall_purity']:.4f} "
              f"(majority baseline {p['majority_baseline']:.4f}) | "
              f"ARI {p['adjusted_rand']:+.4f} | NMI {p['normalized_mutual_info']:.4f} | "
              f"purity vs task type {p['purity_against_task_type']:.4f}")
        for c, info in sorted(p["labels"].items()):
            dom = p["per_cluster"][c]
            print(f"     cluster {c} (n={info['n']:>4}, {dom['dominant_label']} "
                  f"{dom['purity']:.0%}): {', '.join(info['terms'][:6])}")

    verdict = ("recovers" if max(r["adjusted_rand"] for r in results.values()) > 0.10
               else "cuts across")
    print(f"\n  verdict: the discovered structure {verdict} the annotated taxonomy")

    payload = {
        "environment": environment(),
        "n_sentences": len(texts),
        "representation": {"method": "TF-IDF word 1-2 grams -> truncated SVD -> L2",
                           "components": int(X.shape[1]),
                           "note": ("classical LSA, not neural embeddings; the "
                                    "interface takes an embed_fn so this can be "
                                    "re-run with a sentence transformer")},
        "k_sweep": sweep,
        "annotated_type_distribution": {t: int(sum(1 for x in truth if x == t))
                                        for t in sorted(set(truth))},
        "clusterings": {str(k): v for k, v in results.items()},
        "verdict": verdict,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out = REPORTS / "taxonomy.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWritten -> {out}  ({payload['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
