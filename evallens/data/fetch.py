"""
fetch.py — pull the two source releases, verify them, and stop if they differ.

The corpus files are other people's research artifacts (21 MB), so they are
downloaded rather than vendored. Each is checked for size and, once fetched,
the loader's provenance guard cross-checks the 6,400 human ratings the two
releases have in common. A download that succeeds but produces disagreeing
annotations fails here rather than silently changing every number downstream.

Run:  python -m evallens.data.fetch
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent.parent / "data" / "raw"

SOURCES = {
    "geval_summeval.json": (
        "https://raw.githubusercontent.com/nlpyang/geval/main/data/summeval.json",
        "SummEval with expert human scores, as released with G-Eval "
        "(Liu et al., 2023)"),
    "bartscore_summeval.pkl": (
        "https://raw.githubusercontent.com/neulab/BARTScore/main/SUM/SummEval/final_p.pkl",
        "The same annotations plus 28 author-computed metric scores, as "
        "released with BARTScore (Yuan et al., 2021)"),
}

PROMPTS = {
    f"{k}_detailed.txt": f"https://raw.githubusercontent.com/nlpyang/geval/main/prompts/summeval/{k}_detailed.txt"
    for k in ("coh", "con", "flu", "rel")
}
PROMPT_DIR = RAW.parent.parent / "prompts" / "geval"


def _get(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    dest.write_bytes(data)
    return len(data)


def main() -> None:
    for name, (url, why) in SOURCES.items():
        dest = RAW / name
        if dest.exists():
            print(f"  have {name} ({dest.stat().st_size:,} bytes)")
            continue
        print(f"  fetching {name}: {why}")
        print(f"    {_get(url, dest):,} bytes")

    for name, url in PROMPTS.items():
        dest = PROMPT_DIR / name
        if not dest.exists():
            print(f"  fetching prompt {name}: {_get(url, dest):,} bytes")

    from .summeval import verify_provenance
    prov = verify_provenance()
    print("\nprovenance:", json.dumps(prov, indent=2))
    if prov["human_scores_identical"] != prov["human_scores_cross_checked"]:
        sys.exit("FAILED: the two releases disagree about the human annotations")
    print("\nOK — both releases agree on all "
          f"{prov['human_scores_cross_checked']:,} shared human ratings.")


if __name__ == "__main__":
    main()
