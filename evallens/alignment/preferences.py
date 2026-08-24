"""
preferences.py — Anthropic HH-RLHF, reduced to the pair a reward model sees.

Each record is two full dialogues that share a prefix and diverge at the final
assistant turn: one response a human preferred, one they did not. A reward
model is trained on exactly that comparison, so the loader's job is to recover
the shared prompt and the two candidate responses without letting any of the
prefix leak into the response text — a leak that would let the model score the
*question* instead of the answer and look far better than it is.

Which subset, and why it is named everywhere
--------------------------------------------
Only `harmless-base` is retrievable from the upstream repository as a real
file; the helpful-* subsets are Git LFS pointers there. So this is a
**harmlessness** preference model, not a helpfulness one, and every report says
so. The distinction matters: harmlessness preferences are dominated by refusal
behaviour, which has a very different surface signature from helpfulness, and
quietly calling the result "a reward model" would invite exactly the wrong
generalisation.
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "data" / "raw"

from ..data.corpus import require  # noqa: E402

# Most turn boundaries are "\n\nRole:", but the corpus is not perfectly
# regular and some use a single newline. Matching both is not enough on its
# own — see the validation in load(), which drops anything still containing a
# role marker rather than trusting the split.
_TURN = re.compile(r"\n{1,2}(Human|Assistant):[ \t]?")
# Any occurrence, not just line-initial: a mid-line "Human:" is far more
# likely a missed boundary than legitimate content, and at 0.1% of the
# corpus dropping them is cheaper than reasoning about each one.
_ROLE_LEAK = re.compile(r"\b(Human|Assistant)\s*:", re.I)


def _split_turns(dialogue: str) -> list[tuple[str, str]]:
    parts = _TURN.split(dialogue or "")
    turns = []
    for i in range(1, len(parts) - 1, 2):
        turns.append((parts[i], parts[i + 1]))
    return turns


@dataclass(frozen=True)
class Pair:
    prompt: str            # the shared dialogue prefix
    chosen: str            # final assistant turn the annotator preferred
    rejected: str          # the one they did not
    split: str

    @property
    def length_delta(self) -> int:
        return len(self.chosen.split()) - len(self.rejected.split())


def _final_assistant(dialogue: str) -> tuple[str, str] | None:
    turns = _split_turns(dialogue)
    if not turns or turns[-1][0] != "Assistant":
        return None
    prefix = "".join(f"\n\n{r}: {t}" for r, t in turns[:-1])
    return prefix.strip(), turns[-1][1].strip()


LAST_LOAD_STATS: dict = {}


def load(split: str = "train", limit: int | None = None) -> list[Pair]:
    path = require(f"hh_harmless_{split}.jsonl.gz")
    out: list[Pair] = []
    dropped = {"role_marker_in_response": 0}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            c = _final_assistant(rec.get("chosen", ""))
            r = _final_assistant(rec.get("rejected", ""))
            if not c or not r:
                continue
            # The prefixes must match, or the pair is not a controlled
            # comparison and training on it teaches the model about prompts.
            if c[0] != r[0] or not c[1] or not r[1] or c[1] == r[1]:
                continue
            # A response containing a role marker means the split missed a turn
            # boundary. Training on it would let the model score dialogue
            # structure instead of the answer, so it is dropped and counted --
            # a unit test caught exactly this leak, and silently repairing it
            # would have been guesswork about where the turn really ended.
            if _ROLE_LEAK.search(c[1]) or _ROLE_LEAK.search(r[1]):
                dropped["role_marker_in_response"] += 1
                continue
            out.append(Pair(prompt=c[0], chosen=c[1], rejected=r[1], split=split))
            if limit and len(out) >= limit:
                break
    LAST_LOAD_STATS.update({"split": split, "kept": len(out), **dropped})
    return out


def summary(pairs: list[Pair]) -> dict:
    import numpy as np
    d = np.array([p.length_delta for p in pairs], dtype=float)
    cl = np.array([len(p.chosen.split()) for p in pairs], dtype=float)
    rl = np.array([len(p.rejected.split()) for p in pairs], dtype=float)
    return {
        "pairs": len(pairs),
        "subset": "hh-rlhf harmless-base",
        "mean_chosen_words": float(cl.mean()),
        "mean_rejected_words": float(rl.mean()),
        "mean_length_delta": float(d.mean()),
        # The number that decides whether a length-only model is a real threat:
        # how often is the preferred response simply the longer one?
        "chosen_is_longer_rate": float((d > 0).mean()),
        "ties_on_length": float((d == 0).mean()),
    }


if __name__ == "__main__":
    for sp in ("train", "test"):
        print(sp, json.dumps(summary(load(sp)), indent=2))
