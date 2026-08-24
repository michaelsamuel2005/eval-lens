"""
conftest.py — a missing corpus is a skip with instructions, not 52 tracebacks.

The three source corpora are downloaded, not vendored (see
`evallens/data/corpus.py` for why). A fresh clone therefore has no data, and
before this file existed the suite responded to that with 47 errors and 5
failures, all of them raw `FileNotFoundError`s and none of them mentioning the
one command that fixes it. That is a bad first five minutes for anyone reading
the repository, and the cost of fixing it is this file.

Two rules:

  * On a laptop, a `CorpusMissing` becomes a **skip** whose message is the
    fetch command. The tests that do not need the corpus — the drift pins,
    which read the committed `reports/*.json` — still run and still fail if a
    published number has moved.
  * Under CI, it stays a **failure**. There the download is a build step that
    was supposed to have run, so turning its absence into a quiet skip would
    hide a broken workflow behind a green tick.
"""

from __future__ import annotations

import pytest

from evallens.data.corpus import (CORPUS_FILES, FETCH_COMMAND, CorpusMissing,
                                  missing, under_ci)


def pytest_report_header(config) -> str | None:
    """Say up front what is missing, rather than once per skipped test."""
    absent = missing()
    if not absent:
        return None
    where = "CI (missing corpora will FAIL)" if under_ci() else "local"
    return (f"corpus: {len(absent)} of {len(CORPUS_FILES)} files absent [{where}]"
            f" -- run `{FETCH_COMMAND}` to fetch them")


def _demote_to_skip(report, call) -> None:
    """Rewrite a CorpusMissing error as a skip carrying the fetch command."""
    if call.excinfo is None or under_ci():
        return
    if not isinstance(call.excinfo.value, CorpusMissing):
        return
    report.outcome = "skipped"
    # One short line per test; the full explanation is in the header, printed
    # once. A multi-line reason repeated 52 times is the problem again in a
    # different costume.
    report.longrepr = (str(report.fspath), 0,
                       f"Skipped: corpus not fetched -- run `{FETCH_COMMAND}`")


# pytest 8 renamed the hook-wrapper protocol; 7 only has the old one and 9 only
# has the new one. Supporting both is four extra lines and means the repository
# runs on whatever pytest a reader happens to have, which is the whole point of
# the file.
if tuple(int(x) for x in pytest.__version__.split(".")[:1]) >= (8,):
    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(item, call):
        report = yield
        _demote_to_skip(report, call)
        return report
else:  # pragma: no cover - exercised only on pytest 7
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(item, call):
        outcome = yield
        _demote_to_skip(outcome.get_result(), call)
