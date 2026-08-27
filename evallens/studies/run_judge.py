"""
run_judge.py — attach a real model and put the judge row in the table.

Everything else in this repository runs without model weights. This study is
the one that needs them: it scores SummEval with a real LLM judge and drops
the result into the same correlation machinery every other scorer went
through, so the judge is compared on exactly equal terms.

Usage
-----
Local transformers (a Colab T4 is enough for a 1-3B instruct model):

    python -m evallens.studies.run_judge --backend hf --model Qwen/Qwen2.5-1.5B-Instruct

Any OpenAI-compatible endpoint — vLLM's server, Ollama, or a hosted frontier
model as the quality ceiling:

    python -m evallens.studies.run_judge --backend openai --model gpt-4o-mini \
        --base-url https://api.openai.com/v1

Design notes that matter for the result
---------------------------------------
* `--limit` samples *documents*, never individual summaries, so every system
  is scored on the same articles. Sampling items instead would let a system
  look better by being asked easier questions, which is the subtlest way to
  corrupt a leaderboard.
* Judge scores are cached on (scorer, version, input hash). The version string
  contains the backend name and prompt version, so switching model or prompt
  invalidates exactly what it should and nothing else.
* Both the verbatim-prompt implementation and the DeepEval one can be run
  together (`--with-deepeval`). Each appears as its own row in the results,
  so their rank correlation with humans can be compared directly — but this
  script does **not** compute an agreement figure between the two, and no such
  number is reported anywhere. Comparing them is the obvious next step, not a
  thing already done.
"""

from __future__ import annotations

from ..repro import environment, pin_threads

pin_threads(1)          # before numpy: see evallens/repro.py

import argparse
import json
import time
from pathlib import Path

from ..data.summeval import DIMENSIONS, load
from ..harness.registry import Registry
from ..harness.runner import run
from ..scorers import heuristic
from ..scorers.judge import register_pointwise
from ..stats import agreement, bias, correlation

ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports"


def make_backend(kind: str, model: str, base_url: str | None, api_key: str | None):
    if kind == "hf":
        from ..scorers.backends import HFLocalBackend
        return HFLocalBackend(model)
    if kind == "openai":
        from ..scorers.backends import OpenAICompatBackend
        return OpenAICompatBackend(model, base_url=base_url, api_key=api_key)
    if kind == "mock":
        from ..scorers.backends import MockBackend
        return MockBackend()
    raise SystemExit(f"unknown backend '{kind}'")


def sample_by_document(items, limit: int | None):
    if not limit:
        return items
    keep, seen = [], []
    for it in items:
        if it.doc_id not in seen:
            if len(seen) >= limit:
                continue
            seen.append(it.doc_id)
        keep.append(it)
    return keep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", default="hf", choices=("hf", "openai", "mock"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--limit", type=int, default=25,
                    help="number of documents (16 summaries each); 0 = all 100")
    ap.add_argument("--dimensions", nargs="*", default=list(DIMENSIONS))
    ap.add_argument("--with-deepeval", action="store_true")
    ap.add_argument("--bias-sample", type=int, default=100,
                    help="items for the controlled verbosity dose-response; 0 to skip")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)
    items = sample_by_document(load(), args.limit or None)
    docs = len({i.doc_id for i in items})
    print(f"judging {len(items)} summaries over {docs} documents "
          f"with {args.backend}:{args.model}")

    backend = make_backend(args.backend, args.model, args.base_url, args.api_key)
    reg = Registry()
    heuristic.register_all(reg)                      # baselines, same items
    judge_names = register_pointwise(backend, reg, prefix="judge_geval",
                                     dimensions=tuple(args.dimensions))
    if args.with_deepeval:
        from ..scorers.judge_deepeval import register_pointwise as reg_de
        judge_names += reg_de(backend, reg, dimensions=tuple(args.dimensions))

    tag = f"{args.backend}-{args.model.replace('/', '_')}"
    run_result = run(items, reg, run_id=f"judge-{tag}-{int(t0)}",
                     telemetry_path=REPORTS / f"telemetry_judge_{tag}.jsonl",
                     cache_path=REPORTS / f".cache_judge_{tag}.json",
                     progress_every=max(1, len(items) // 10))
    print(f"  {run_result.n_scores} scores, {run_result.n_errors} errors, "
          f"{run_result.cache_hits} cache hits")

    values = {n: [reg.get(n)(it).value for it in items] for n in reg.names()}
    modes: dict[str, dict] = {}
    for n in judge_names:
        seen: dict[str, int] = {}
        for it in items[: min(50, len(items))]:
            d = reg.get(n)(it).detail or {}
            seen[d.get("mode", d.get("implementation", "unknown"))] = \
                seen.get(d.get("mode", d.get("implementation", "unknown")), 0) + 1
        modes[n] = seen

    ceilings = agreement.ceiling(items)
    results = {}
    for dim in args.dimensions:
        rows = correlation.compare(items, values, dim, n_boot=1000)
        for r in rows:
            rho = r["summary_level"].get("spearman")
            if rho is not None:
                r["ceiling_check"] = agreement.check_ceiling(rho, dim, ceilings)
            r["family"] = reg.get(r["scorer"]).family
        results[dim] = rows
        jr = [r for r in rows if r["scorer"].startswith("judge_")]
        for r in jr:
            print(f"  {dim:12} {r['scorer']:28} rho={r['summary_level']['spearman']:+.4f} "
                  f"({(r['ceiling_check']['fraction_of_ceiling'] or 0):.0%} of ceiling)")

    verbosity = {}
    if args.bias_sample:
        for n in judge_names:
            dr = bias.dose_response(reg.get(n), items[: args.bias_sample],
                                    doses=(0, 1, 2, 4))
            verbosity[n] = dr
            s = dr["score_change_per_100_words"]
            print(f"  verbosity {n:28} {s:+.4f} per 100 words"
                  if s is not None else f"  verbosity {n}: not measurable")

    payload = {
        "environment": environment(),
        "backend": {"kind": args.backend, "model": args.model,
                    "name": getattr(backend, "name", "unknown"),
                    # Which dtype actually loaded, and under which keyword.
                    # A judge number that came off an fp16 T4 and one off a
                    # bf16 A100 are not guaranteed identical, so the report
                    # says which this was rather than leaving it to be guessed.
                    "dtype": getattr(backend, "loaded_dtype", None),
                    "dtype_kwarg": getattr(backend, "dtype_kwarg", None),
                    "device": getattr(backend, "device", None)},
        "sampling": {"documents": docs, "items": len(items),
                     "unit": "document (every system scored on the same articles)"},
        "scoring_modes": modes,
        "human_ceiling": ceilings,
        "results": results,
        "verbosity_dose_response": verbosity,
        "run": run_result.as_dict(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out = Path(args.out) if args.out else REPORTS / f"judge_{tag}.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWritten -> {out}  ({payload['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
