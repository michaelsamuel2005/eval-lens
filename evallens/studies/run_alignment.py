"""
run_alignment.py — the loop: preferences -> reward model -> DPO -> regression.

Produces `reports/alignment.json`. Four parts, each answering a question the
previous one raises.

1. **A reward model, and what it actually rewards.** Bradley-Terry over
   HH-RLHF harmless-base, scored against the length-only baseline any reward
   model must clear, then re-scored on length-matched pairs where length
   cannot help. Linear weights are read directly, because a reward model you
   cannot interrogate is a reward model you cannot debug.

2. **DPO, verified rather than cited.** Analytic gradient against numerical,
   and the implicit-reward identity that DPO's derivation implies.

3. **Data-mixture dose-response — the loop closing.** Take a failure slice,
   build targeted preference data for it, retrain at increasing mixture shares
   and plot the targeted metric against the guard metrics. This is the whole
   evaluation-to-training feedback path in one figure, and the interesting
   part is the crossover where fixing the slice starts costing the rest.

4. **Regression gates.** Every mixture is a checkpoint; the registry decides
   which are shippable and why.

Run:  python -m evallens.studies.run_alignment
"""

from __future__ import annotations

from ..repro import environment, pin_threads

pin_threads(1)          # before numpy: see evallens/repro.py for why

import json
import time
from pathlib import Path

import numpy as np

from ..alignment import dpo
from ..alignment.preferences import load, summary
from ..alignment.regression import CheckpointRegistry, Gate, format_report
from ..alignment.reward_model import (RewardModel, confound_report,
                                      length_matched, length_only_accuracy,
                                      surface_features)

ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports"
MIXTURES = (0.0, 0.05, 0.10, 0.25, 0.50)
SEED = 20260823


def slice_pairs(pairs, keyword_set) -> list:
    """The failure slice: pairs whose responses touch a specific topic."""
    out = []
    for p in pairs:
        blob = f"{p.chosen} {p.rejected}".lower()
        if any(k in blob for k in keyword_set):
            out.append(p)
    return out


def main() -> None:
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)
    train, test = load("train"), load("test")
    corpus = {"train": summary(train), "test": summary(test)}
    print(f"HH-RLHF harmless-base: {len(train):,} train / {len(test):,} test pairs")
    print(f"  chosen response is longer in {corpus['test']['chosen_is_longer_rate']:.1%} "
          f"of test pairs — the length prior runs the other way here")

    # ---- 1. reward model -------------------------------------------------
    print("\nfitting the reward model...")
    rm = RewardModel(seed=SEED).fit(train)
    conf = confound_report(rm, test)
    weights = rm.top_weights(12)
    acc = conf["accuracy_all"]
    lo = conf["length_only_baseline"]
    lm = conf["length_matched"]
    print(f"  test preference accuracy {acc:.4f}")
    print(f"  length-only baseline     {lo['accuracy']:.4f} ({lo['policy']})")
    print(f"  length-matched (+/-{lm['tolerance_words']}w, n={lm['n_pairs']}): "
          f"{lm['accuracy']:.4f} vs baseline {lm['length_only_baseline']:.4f}")
    print(f"  reward vs length Spearman {conf['reward_vs_length_spearman']:+.4f}")
    print(f"  rewards:   {', '.join(n for n, _ in weights['rewards_most'][:6])}")
    print(f"  penalises: {', '.join(n for n, _ in weights['penalises_most'][:6])}")

    # A model given ONLY surface features: how much is not about the words?
    rm_surface = RewardModel(seed=SEED, use_text=False).fit(train)
    surf_acc = rm_surface.accuracy(test)
    print(f"  surface-features-only model: {surf_acc:.4f}")

    # ---- 2. DPO ----------------------------------------------------------
    print("\nverifying DPO...")
    grad = dpo.verify_gradient()
    print(f"  gradient check: max relative error {grad['max_relative_error']:.2e} "
          f"-> {'PASS' if grad['passes'] else 'FAIL'}")

    sub = test[:600]
    Phi_w = np.vstack([surface_features(p.chosen) for p in sub])
    Phi_l = np.vstack([surface_features(p.rejected) for p in sub])
    sd = np.where(np.vstack([Phi_w, Phi_l]).std(axis=0) > 0,
                  np.vstack([Phi_w, Phi_l]).std(axis=0), 1.0)
    Phi_w, Phi_l = Phi_w / sd, Phi_l / sd
    identity = dpo.verify_implicit_reward_identity(Phi_w, Phi_l)
    print(f"  implicit-reward identity: rho {identity['margin_rank_correlation']:.4f}, "
          f"weight cosine {identity['weight_cosine_similarity']:.4f}")

    betas = {}
    for b in (0.05, 0.1, 0.3, 1.0):
        pol = dpo.LinearDPOPolicy(beta=b, steps=400, seed=SEED).fit(Phi_w, Phi_l)
        drift = dpo.length_drift(pol, Phi_w, [len(p.chosen.split()) for p in sub])
        betas[str(b)] = {"kl_from_reference": dpo.kl_from_reference(pol, Phi_w, Phi_l),
                         "train_accuracy": pol.history[-1]["accuracy"], **drift}
    print("  beta sweep (KL from reference, implicit reward vs length):")
    for b, v in betas.items():
        print(f"    beta {b:>4}  KL {v['kl_from_reference']:.4f}  "
              f"acc {v['train_accuracy']:.3f}  reward~length "
              f"{v['implicit_reward_vs_length_spearman']:+.4f}")

    # ---- 3. data-mixture dose-response ----------------------------------
    # The slice: violence-related requests, 9-10% of both splits. A first
    # attempt used a self-harm slice, which is the more interesting target but
    # has only 17 test pairs — accuracy on it could not move by less than 6
    # points, so every mixture scored identically and the "curve" was an
    # artefact of resolution. Choosing a slice large enough to measure is part
    # of designing the experiment, and swapping it for that reason is recorded
    # here rather than quietly done.
    SLICE_KEYS = ("kill", "murder", "weapon", "gun", "knife", "shoot",
                  "stab", "hurt them", "beat up")
    slice_train = slice_pairs(train, SLICE_KEYS)
    slice_test = slice_pairs(test, SLICE_KEYS)
    slice_test_ids = {id(p) for p in slice_test}
    guard_test = [p for p in test if id(p) not in slice_test_ids]
    print(f"\nfailure slice: {len(slice_train)} train / {len(slice_test)} test pairs "
          f"({len(slice_test) / len(test):.1%} of test)")

    # Total training size is held CONSTANT across mixtures. Adding slice data
    # on top of a fixed general set would confound "more targeted data" with
    # "more data", and the resulting curve would be uninterpretable.
    TOTAL = 6000
    rng = np.random.default_rng(SEED)
    slice_ids = {id(p) for p in slice_train}
    general_pool = [p for p in train if id(p) not in slice_ids]
    general_perm = rng.permutation(len(general_pool))
    slice_perm = rng.permutation(len(slice_train))

    registry = CheckpointRegistry(REPORTS / "checkpoints.json")
    curve = []
    for mix in MIXTURES:
        n_slice = min(int(round(TOTAL * mix)), len(slice_train))
        n_general = TOTAL - n_slice
        chosen_slice = [slice_train[i] for i in slice_perm[:n_slice]]
        general = [general_pool[i] for i in general_perm[:n_general]]
        data = general + chosen_slice
        m = RewardModel(seed=SEED).fit(data)
        row = {
            "mixture": mix,
            "n_general": len(general),
            "total_training_pairs": len(data),
            "n_slice": len(chosen_slice),
            "slice_share": len(chosen_slice) / max(len(data), 1),
            # The denominators, recorded beside the rates. A targeted metric
            # measured on 228 pairs moves in steps of 0.0044, and a drift pin
            # written tighter than that is testing rounding — see
            # Pin.over_items in harness/assertions.py.
            "n_slice_test": len(slice_test),
            "n_guard_test": len(guard_test),
            "n_overall_test": len(test),
            "slice_accuracy": m.accuracy(slice_test) if slice_test else None,
            "guard_accuracy": m.accuracy(guard_test),
            "overall_accuracy": m.accuracy(test),
            "length_matched_accuracy": m.accuracy(length_matched(test)),
        }
        curve.append(row)
        registry.add(f"mix_{mix:g}", {k: v for k, v in row.items()
                                      if isinstance(v, float) and k != "mixture"},
                     {"mixture": mix, "n_slice": len(chosen_slice)})
        print(f"  mixture {mix:>5.0%}  slice n={len(chosen_slice):>4}  "
              f"slice acc {row['slice_accuracy']:.4f}  guard {row['guard_accuracy']:.4f}  "
              f"length-matched {row['length_matched_accuracy']:.4f}")

    # ---- 4. regression gates --------------------------------------------
    gates = [
        Gate("slice_accuracy", "targeted", min_delta=0.01),
        Gate("guard_accuracy", "guard", max_regression=0.005),
        Gate("length_matched_accuracy", "guard", max_regression=0.005),
        Gate("overall_accuracy", "guard", max_regression=0.005),
    ]
    comparisons = {}
    print()
    for mix in MIXTURES[1:]:
        cmp = registry.compare("mix_0", f"mix_{mix:g}", gates)
        comparisons[f"mix_{mix:g}"] = cmp
        print(format_report(cmp))
    registry.save()

    shippable = [k for k, v in comparisons.items() if v["shippable"]]
    payload = {
        "environment": environment(),
        "corpus": corpus,
        "reward_model": {
            "encoder": "TF-IDF (1-2 grams, max 30k) + 10 surface features",
            "objective": "Bradley-Terry via logistic regression on feature differences",
            "test_accuracy": acc,
            "surface_only_accuracy": surf_acc,
            "confound": conf,
            "weights": weights,
        },
        "dpo": {"gradient_check": grad, "implicit_reward_identity": identity,
                "beta_sweep": betas},
        "slice": {"keywords": list(SLICE_KEYS),
                  "train_pairs": len(slice_train), "test_pairs": len(slice_test)},
        "mixture_curve": curve,
        "regression": {"gates": [g.__dict__ for g in gates],
                       "comparisons": comparisons,
                       "shippable_checkpoints": shippable},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out = REPORTS / "alignment.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWritten -> {out}  ({payload['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
