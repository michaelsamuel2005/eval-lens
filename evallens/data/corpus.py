"""
corpus.py — one clear error when the corpora are not on disk yet.

The three source corpora are 21 MB of other people's research artifacts. They
are downloaded rather than vendored, which is the right call for provenance —
the repository never becomes a second, drifting copy of someone else's release
— but it means a fresh clone has no data until `evallens.data.fetch` has run.

Before this module existed, that clone ran the suite and got 47 errors and 5
failures, every one of them a bare `FileNotFoundError` several frames deep in a
loader, and not one of them saying the words "run the fetch command". A
reviewer meeting a repository that way concludes it is broken, and they are not
being unfair: an unactionable error is a defect, even when the code behind it
is correct.

So every read of a corpus file goes through `require()`, which raises a
`CorpusMissing` naming the file, its size, and the exact command that produces
it. `tests/conftest.py` turns the same exception into a skip with that message
attached — except under CI, where a missing corpus must fail the build, because
there the download is a step that was supposed to have run.
"""

from __future__ import annotations

import os
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent.parent / "data" / "raw"

# name -> (approximate size, which study needs it)
CORPUS_FILES = {
    "geval_summeval.json": ("3 MB", "Project A: the judge study"),
    "bartscore_summeval.pkl": ("13 MB", "Project A: the published neural baselines"),
    "ragtruth_response.jsonl": ("14 MB", "Project B: hallucination, taxonomy, RAG"),
    "ragtruth_source_info.jsonl": ("12 MB", "Project B: the grounding passages"),
    "hh_harmless_train.jsonl.gz": ("12 MB", "Project C: preference pairs"),
    "hh_harmless_test.jsonl.gz": ("1 MB", "Project C: the held-out split"),
}

FETCH_COMMAND = "python -m evallens.data.fetch"


class CorpusMissing(FileNotFoundError):
    """A source corpus has not been downloaded yet. Recoverable, and says how."""


def require(name: str) -> Path:
    """Return the path to a corpus file, or explain precisely how to get it."""
    path = RAW / name
    if path.exists():
        return path
    size, used_by = CORPUS_FILES.get(name, ("", "this study"))
    missing = [n for n in CORPUS_FILES if not (RAW / n).exists()]
    raise CorpusMissing(
        f"{name} is not in data/raw/ yet ({size}, needed for {used_by}).\n"
        f"The corpora are downloaded rather than vendored, so a fresh clone "
        f"fetches them once:\n\n    {FETCH_COMMAND}\n\n"
        f"{len(missing)} of {len(CORPUS_FILES)} corpus files are currently missing.")


def missing() -> list[str]:
    """Which corpus files are absent. Empty list means everything is present."""
    return [n for n in CORPUS_FILES if not (RAW / n).exists()]


def under_ci() -> bool:
    """CI must fail on a missing corpus; a laptop should skip and say why.

    GitHub Actions sets CI=true. The distinction matters: in CI the fetch is a
    build step that was supposed to have run, so silence there would hide a
    broken workflow. On a laptop the same state just means "not downloaded yet".
    """
    return os.environ.get("CI", "").lower() in ("1", "true", "yes")
