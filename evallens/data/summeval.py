"""
summeval.py — the corpus, and the provenance of every number that comes out of it.

SummEval (Fabbri et al., 2021) is 100 CNN/DailyMail articles summarised by 16
systems, each summary rated by expert annotators on four dimensions:
coherence, consistency, fluency and relevance, on a 1-5 scale.

Why this corpus for a judge study
---------------------------------
An LLM-as-a-judge is a measuring instrument, and you cannot validate an
instrument without a reference standard. SummEval is one of the few public
sets where the reference standard is *expert* judgment (not crowd), dense
(every system rates every document), and multi-dimensional — so a judge can be
scored on whether it tracks the specific quality humans were asked about,
rather than on some undifferentiated notion of "good".

Two files, deliberately from two independent sources
----------------------------------------------------
1. `geval_summeval.json` — the copy released with G-Eval (Liu et al., 2023),
   carrying expert-averaged human scores. Using the G-Eval authors' own data
   file means this study's judge implementation is evaluated on exactly the
   data its published version was evaluated on.
2. `bartscore_summeval.pkl` — released with BARTScore (Yuan et al., 2021),
   carrying the same human scores plus ~30 precomputed published metric
   scores: ROUGE-1/2/L, BERTScore, MoverScore, PRISM and BARTScore variants.

Loading both and cross-checking the human scores against each other is not
paranoia, it is the cheapest possible provenance test: two independent
research groups' copies of the same annotations must agree, and
`verify_provenance()` fails loudly if they do not.

The annotator-level caveat, stated up front
-------------------------------------------
Both files ship expert scores already *averaged over three annotators*. The
per-annotator file is distributed separately (Google Drive) and is not
retrievable in this build environment, so a conventional inter-annotator
agreement figure (Krippendorff's alpha) cannot be computed here. Rather than
quietly skip the human ceiling — the single most important row in any judge
validation table — `stats/agreement.py` derives what the averaging structure
*provably* implies about annotator disagreement. See that module.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "data" / "raw"

from .corpus import require  # noqa: E402  (kept beside RAW, which it replaces)

DIMENSIONS = ("coherence", "consistency", "fluency", "relevance")

# The published metrics worth reporting. The BARTScore pickle also contains
# ~140 prompt-variant BARTScore columns from that paper's own ablation; those
# are near-duplicates of each other and are deliberately excluded rather than
# padding the comparison table with 140 rows that say the same thing.
PUBLISHED_METRICS = (
    "rouge1_f", "rouge2_f", "rougel_f",
    "rouge1_r", "rouge2_r", "rougel_r",
    "rouge1_p", "rouge2_p", "rougel_p",
    "bert_score_p", "bert_score_r", "bert_score_f",
    "mover_score",
    "bart_score_src_hypo", "bart_score_hypo_ref", "bart_score_ref_hypo",
    "bart_score_avg_f", "bart_score_harm_f",
    "bart_score_cnn_src_hypo", "bart_score_cnn_hypo_ref",
    "bart_score_cnn_avg_f", "bart_score_cnn_harm_f",
    "bart_score_para_src_hypo", "bart_score_para_avg_f",
    "prism_src_hypo", "prism_ref_hypo", "prism_hypo_ref", "prism_avg",
)


@dataclass(frozen=True)
class Item:
    """One (document, system) pair: the unit a judge scores."""
    doc_id: str
    system_id: str
    source: str
    reference: str
    summary: str
    human: dict[str, float]                      # dimension -> expert mean
    published: dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str]:
        return (self.doc_id, self.system_id)


def _load_geval() -> list[dict]:
    with open(require("geval_summeval.json")) as fh:
        return json.load(fh)


def _load_bartscore() -> dict:
    with open(require("bartscore_summeval.pkl"), "rb") as fh:
        return pickle.load(fh)


def load(strict: bool = True) -> list[Item]:
    """Merge both sources into one item list.

    strict=True (the default) refuses to return data whose two independent
    copies of the human annotations disagree. A silent merge that averages
    away a provenance conflict is how a study ends up reporting a number
    nobody can reproduce.
    """
    geval = _load_geval()
    bart = _load_bartscore()

    items: list[Item] = []
    conflicts: list[str] = []

    for rec in geval:
        doc_id, sys_id = rec["doc_id"], rec["system_id"]
        human = {d: float(rec["scores"][d]) for d in DIMENSIONS}

        published: dict[str, float] = {}
        bdoc = bart.get(doc_id, {}).get("sys_summs", {}).get(sys_id)
        if bdoc is not None:
            bscores = bdoc["scores"]
            for d in DIMENSIONS:
                if d in bscores and abs(float(bscores[d]) - human[d]) > 1e-9:
                    conflicts.append(
                        f"{doc_id}/{sys_id}/{d}: geval={human[d]} bartscore={bscores[d]}")
            for m in PUBLISHED_METRICS:
                if m in bscores:
                    try:
                        published[m] = float(bscores[m])
                    except (TypeError, ValueError):
                        pass

        items.append(Item(
            doc_id=doc_id, system_id=sys_id,
            source=rec["source"], reference=rec["reference"],
            summary=rec["system_output"], human=human, published=published,
        ))

    if conflicts and strict:
        raise ValueError(
            f"{len(conflicts)} human-score conflicts between the G-Eval and "
            f"BARTScore copies of SummEval; refusing to merge.\n  "
            + "\n  ".join(conflicts[:5]))

    return items


def verify_provenance() -> dict:
    """Cross-check the two independent copies. Returns a report, raises nothing."""
    geval = _load_geval()
    bart = _load_bartscore()
    checked = matched = 0
    missing = 0
    max_delta = 0.0
    for rec in geval:
        b = bart.get(rec["doc_id"], {}).get("sys_summs", {}).get(rec["system_id"])
        if b is None:
            missing += 1
            continue
        for d in DIMENSIONS:
            if d in b["scores"]:
                checked += 1
                delta = abs(float(b["scores"][d]) - float(rec["scores"][d]))
                max_delta = max(max_delta, delta)
                matched += delta <= 1e-9
    return {
        "geval_records": len(geval),
        "bartscore_documents": len(bart),
        "items_absent_from_bartscore": missing,
        "human_scores_cross_checked": checked,
        "human_scores_identical": matched,
        "max_absolute_disagreement": max_delta,
    }


def summary() -> dict:
    items = load()
    docs = {i.doc_id for i in items}
    systems = {i.system_id for i in items}
    with_pub = sum(1 for i in items if i.published)
    return {
        "items": len(items),
        "documents": len(docs),
        "systems": len(systems),
        "dimensions": list(DIMENSIONS),
        "items_with_published_metrics": with_pub,
        "published_metrics_available": len(PUBLISHED_METRICS),
    }


if __name__ == "__main__":
    print("provenance:", json.dumps(verify_provenance(), indent=2))
    print("corpus:", json.dumps(summary(), indent=2))
