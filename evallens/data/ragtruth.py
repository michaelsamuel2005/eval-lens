"""
ragtruth.py — RAGTruth, reduced to the unit a detector actually scores.

RAGTruth (Niu et al., ACL 2024) is 17,790 responses from six models over 2,965
retrieval-grounded prompts, with hallucinated **character spans** annotated by
hand and typed into four categories. It is the right corpus for this study for
three reasons a purpose-built one usually isn't:

  * the labels are spans, not a per-response flag, so a detector can be scored
    on *where* it says the model went wrong rather than only whether;
  * every source is answered by all six models, which gives a natural sample
    set for consistency-based detection without generating anything;
  * the four annotated hallucination types are a published taxonomy, so an
    unsupervised error taxonomy discovered here can be checked against a
    ground truth instead of admired.

Sentence-level reduction
------------------------
Detectors in this literature score sentences, so spans are reduced to sentence
labels: a sentence is hallucinated if any annotated span overlaps it. That is
the standard reduction and it is lossy in a way worth naming — a one-word
fabricated date makes its whole sentence positive, so sentence-level precision
is measured against a coarser target than the annotators produced.

Two honest notes on the sampling design
---------------------------------------
1. SelfCheckGPT's premise is that a model asked the same question repeatedly
   contradicts itself when it is fabricating. The six responses here come from
   six *different* models, not six samples from one. That is a related but
   distinct signal — cross-model rather than self-consistency — and the module
   that uses it says so in its name and its report. Claiming it as
   SelfCheckGPT proper would be measuring a different thing under a borrowed
   name.
2. Only the test split is used for reported numbers. The train split exists
   and is left alone, so nothing here is tuned on what it reports.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "data" / "raw"

from .corpus import require  # noqa: E402

LABEL_TYPES = ("Evident Conflict", "Subtle Conflict",
               "Evident Baseless Info", "Subtle Baseless Info")
TASK_TYPES = ("QA", "Summary", "Data2txt")

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """(start, end, text) for each sentence, offsets into the original string."""
    out, pos = [], 0
    for piece in _SENT_SPLIT.split(text or ""):
        if piece is None:
            continue
        idx = text.find(piece, pos) if piece else -1
        if idx < 0:
            continue
        if piece.strip():
            out.append((idx, idx + len(piece), piece))
        pos = idx + len(piece)
    return out


@dataclass
class Sentence:
    response_id: int
    source_id: int
    model: str
    task_type: str
    index: int
    text: str
    start: int
    end: int
    hallucinated: bool
    label_types: tuple[str, ...] = ()


@dataclass
class Response:
    id: int
    source_id: int
    model: str
    task_type: str
    split: str
    prompt: str
    context: str
    text: str
    spans: list[dict] = field(default_factory=list)
    sentences: list[Sentence] = field(default_factory=list)

    @property
    def hallucinated(self) -> bool:
        return bool(self.spans)


def _context_of(src: dict) -> str:
    """The grounding material the model was given, as a single string."""
    info = src.get("source_info")
    if isinstance(info, str):
        return info
    if isinstance(info, dict):
        parts = []
        for k, v in info.items():
            parts.append(f"{k}: {v}" if not isinstance(v, (list, dict))
                         else f"{k}: {json.dumps(v, ensure_ascii=False)}")
        return "\n".join(parts)
    return json.dumps(info, ensure_ascii=False) if info is not None else ""


def load(split: str | None = "test", task_types: tuple[str, ...] | None = None,
         limit_sources: int | None = None) -> list[Response]:
    sources = {}
    with open(require("ragtruth_source_info.jsonl")) as fh:
        for line in fh:
            s = json.loads(line)
            sources[s["source_id"]] = s

    keep_src = None
    if limit_sources:
        ordered = sorted(sources)
        keep_src = set(ordered[:limit_sources])

    out: list[Response] = []
    with open(require("ragtruth_response.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if split and r["split"] != split:
                continue
            src = sources.get(r["source_id"])
            if src is None:
                continue
            tt = src["task_type"]
            if task_types and tt not in task_types:
                continue
            if keep_src is not None and r["source_id"] not in keep_src:
                continue

            spans = []
            for lab in r.get("labels") or []:
                try:
                    spans.append({"start": int(lab["start"]), "end": int(lab["end"]),
                                  "text": lab.get("text", ""),
                                  "label_type": lab.get("label_type", "")})
                except (TypeError, ValueError, KeyError):
                    continue

            resp = Response(id=r["id"], source_id=r["source_id"], model=r["model"],
                            task_type=tt, split=r["split"],
                            prompt=src.get("prompt", ""), context=_context_of(src),
                            text=r["response"], spans=spans)

            for i, (a, b, txt) in enumerate(split_sentences(resp.text)):
                hit = [s for s in spans if s["start"] < b and s["end"] > a]
                resp.sentences.append(Sentence(
                    response_id=resp.id, source_id=resp.source_id, model=resp.model,
                    task_type=tt, index=i, text=txt, start=a, end=b,
                    hallucinated=bool(hit),
                    label_types=tuple(sorted({h["label_type"] for h in hit if h["label_type"]})),
                ))
            out.append(resp)
    return out


def by_source(responses: list[Response]) -> dict[int, list[Response]]:
    """Group the six models' answers to the same prompt — the sample set."""
    g: dict[int, list[Response]] = {}
    for r in responses:
        g.setdefault(r.source_id, []).append(r)
    return g


def summary(responses: list[Response]) -> dict:
    sents = [s for r in responses for s in r.sentences]
    from collections import Counter
    return {
        "responses": len(responses),
        "sources": len({r.source_id for r in responses}),
        "models": sorted({r.model for r in responses}),
        "task_types": dict(Counter(r.task_type for r in responses)),
        "responses_with_hallucination": sum(1 for r in responses if r.hallucinated),
        "sentences": len(sents),
        "hallucinated_sentences": sum(1 for s in sents if s.hallucinated),
        "sentence_positive_rate": (sum(1 for s in sents if s.hallucinated) / len(sents)
                                   if sents else 0.0),
        "annotated_spans": sum(len(r.spans) for r in responses),
        "label_type_counts": dict(Counter(
            sp["label_type"] for r in responses for sp in r.spans if sp["label_type"])),
    }


if __name__ == "__main__":
    print(json.dumps(summary(load(split="test")), indent=2))
