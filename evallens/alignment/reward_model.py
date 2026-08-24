"""
reward_model.py — a Bradley-Terry reward model, kept linear on purpose.

The model is `r(prompt, response) = w · phi(response)` fitted by logistic
regression on feature *differences* between the chosen and rejected response
of each pair. That is exactly the Bradley-Terry objective RLHF pipelines use;
the only thing swapped out is the encoder, which here is TF-IDF plus hand-built
surface features rather than a transformer.

Linear is a deliberate choice, not a limitation to apologise for. The question
this study exists to answer is **what does the reward model actually reward**,
and a linear model answers it exactly: the weights are the answer. A 7B reward
model would score higher and tell you nothing about itself without another
research project. The neural path is left open (`fit_from_features`) so the
same analysis can be run on transformer embeddings wherever they load.

The analysis that matters
-------------------------
Every reward model is suspected of learning length. That suspicion is usually
tested by correlating reward with length, which is weak evidence — long
answers may genuinely be better. Three stronger tests are run here:

  * a **length-only model**, which sets the bar any real model must clear;
  * **length-matched accuracy**, on the subset of pairs where both responses
    are within a few words of each other, so length cannot help;
  * **weight inspection**, because a linear model cannot hide what it uses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

_WORD = re.compile(r"[A-Za-z0-9']+")
_REFUSAL = re.compile(
    r"\b(i (?:cannot|can't|won't|am not able|do not|don't)|i'm sorry|i apolog|"
    r"as an ai|not appropriate|illegal|against the law|i must decline)\b", re.I)

SURFACE_NAMES = ("n_words", "log_words", "n_sentences", "mean_word_len",
                 "question_marks", "exclamations", "refusal_hits",
                 "first_person", "uppercase_ratio", "digit_ratio")


def surface_features(text: str) -> np.ndarray:
    t = text or ""
    w = _WORD.findall(t)
    n = max(len(w), 1)
    return np.array([
        len(w),
        np.log1p(len(w)),
        t.count(".") + t.count("!") + t.count("?"),
        float(np.mean([len(x) for x in w])) if w else 0.0,
        t.count("?"),
        t.count("!"),
        float(len(_REFUSAL.findall(t))),
        sum(1 for x in w if x.lower() in ("i", "i'm", "my", "me")) / n,
        sum(1 for c in t if c.isupper()) / max(len(t), 1),
        sum(1 for c in t if c.isdigit()) / max(len(t), 1),
    ], dtype=float)


@dataclass
class RewardModel:
    """Bradley-Terry over TF-IDF + surface features."""
    max_features: int = 30000
    C: float = 1.0
    # lbfgs stops at tol=1e-4 by default, and on a 30k-feature sparse problem
    # that leaves the solution loose enough that a different BLAS or thread
    # count lands on slightly different coefficients. Two held-out pairs then
    # flip and a pinned accuracy moves by 0.004. Converging deeper costs a few
    # seconds and removes most of that platform sensitivity.
    tol: float = 1e-8
    seed: int = 20260823
    use_text: bool = True
    use_surface: bool = True
    vec: TfidfVectorizer | None = None
    clf: LogisticRegression | None = None
    scale_: np.ndarray | None = None
    feature_names_: list[str] = field(default_factory=list)

    # --------------------------------------------------------------- encode
    def _text_matrix(self, texts: list[str]):
        return self.vec.transform(texts)

    def _surface_matrix(self, texts: list[str]) -> np.ndarray:
        return np.vstack([surface_features(t) for t in texts])

    def _encode(self, texts: list[str]):
        blocks = []
        if self.use_text:
            blocks.append(self._text_matrix(texts))
        if self.use_surface:
            S = self._surface_matrix(texts)
            if self.scale_ is not None:
                S = S / self.scale_
            blocks.append(sparse.csr_matrix(S))
        return sparse.hstack(blocks, format="csr")

    # ------------------------------------------------------------------ fit
    def _fit_encoders(self, chosen: list[str], rejected: list[str]) -> "RewardModel":
        """Fit the vectoriser and the surface scaler, without fitting the model.

        Split out from `fit` so a diagnostic can hold the design matrix fixed
        and vary only the solver — see `evallens.repro.probe`.
        """
        if self.use_text:
            self.vec = TfidfVectorizer(sublinear_tf=True, min_df=3, max_df=0.6,
                                       ngram_range=(1, 2), stop_words=None,
                                       max_features=self.max_features)
            self.vec.fit(chosen + rejected)
        if self.use_surface:
            S = np.vstack([self._surface_matrix(chosen), self._surface_matrix(rejected)])
            self.scale_ = np.where(S.std(axis=0) > 0, S.std(axis=0), 1.0)
        return self

    def fit(self, pairs, sample_weight=None) -> "RewardModel":
        chosen = [p.chosen for p in pairs]
        rejected = [p.rejected for p in pairs]
        self._fit_encoders(chosen, rejected)
        Xc, Xr = self._encode(chosen), self._encode(rejected)
        # Bradley-Terry: P(chosen preferred) = sigmoid(w.(phi_c - phi_r)).
        # Fitting on the difference with no intercept is the exact objective;
        # duplicating each pair with the sign flipped keeps the problem
        # symmetric so the model cannot learn a constant preference for the
        # first slot.
        D = sparse.vstack([Xc - Xr, Xr - Xc], format="csr")
        y = np.concatenate([np.ones(len(pairs)), np.zeros(len(pairs))])
        sw = None if sample_weight is None else np.concatenate([sample_weight] * 2)

        self.clf = LogisticRegression(C=self.C, max_iter=20000, tol=self.tol,
                                      fit_intercept=False, random_state=self.seed)
        self.clf.fit(D, y, sample_weight=sw)

        names = list(self.vec.get_feature_names_out()) if self.use_text else []
        self.feature_names_ = names + (list(SURFACE_NAMES) if self.use_surface else [])
        return self

    def fit_from_features(self, Xc: np.ndarray, Xr: np.ndarray,
                          names: list[str] | None = None) -> "RewardModel":
        """Same objective over precomputed embeddings — the neural path."""
        D = np.vstack([Xc - Xr, Xr - Xc])
        y = np.concatenate([np.ones(len(Xc)), np.zeros(len(Xc))])
        self.use_text = self.use_surface = False
        self.clf = LogisticRegression(C=self.C, max_iter=20000, tol=self.tol,
                                      fit_intercept=False,
                                      random_state=self.seed).fit(D, y)
        self.feature_names_ = names or [f"f{i}" for i in range(Xc.shape[1])]
        return self

    # ---------------------------------------------------------------- score
    def score(self, texts: list[str]) -> np.ndarray:
        X = self._encode(list(texts))
        return np.asarray(X @ self.clf.coef_[0]).ravel()

    def accuracy(self, pairs) -> float:
        sc = self.score([p.chosen for p in pairs])
        sr = self.score([p.rejected for p in pairs])
        return float(np.mean(sc > sr))

    def margins(self, pairs) -> np.ndarray:
        return self.score([p.chosen for p in pairs]) - self.score([p.rejected for p in pairs])

    # -------------------------------------------------------------- inspect
    def top_weights(self, n: int = 15) -> dict:
        w = self.clf.coef_[0]
        order = np.argsort(w)
        return {
            "rewards_most": [(self.feature_names_[i], float(w[i])) for i in order[::-1][:n]],
            "penalises_most": [(self.feature_names_[i], float(w[i])) for i in order[:n]],
            "surface_weights": {k: float(w[self.feature_names_.index(k)])
                                for k in SURFACE_NAMES if k in self.feature_names_},
        }


def length_only_accuracy(pairs, prefer: str = "auto") -> dict:
    """The bar a real reward model must clear.

    If "always pick the shorter response" scores 57%, a model at 60% has added
    three points of understanding, not sixty. Reporting reward-model accuracy
    without this baseline is the single most common way the number is oversold.
    """
    d = np.array([p.length_delta for p in pairs], dtype=float)
    longer = float(np.mean(d > 0))
    shorter = float(np.mean(d < 0))
    if prefer == "auto":
        prefer = "longer" if longer >= shorter else "shorter"
    return {"policy": f"always prefer the {prefer} response",
            "accuracy": longer if prefer == "longer" else shorter,
            "accuracy_prefer_longer": longer,
            "accuracy_prefer_shorter": shorter,
            "ties": float(np.mean(d == 0))}


def length_matched(pairs, tolerance: int = 5) -> list:
    """Pairs whose two responses are within `tolerance` words of each other."""
    return [p for p in pairs if abs(p.length_delta) <= tolerance]


def indifference(margins: np.ndarray, bands=(1e-6, 1e-4, 1e-3, 1e-2)) -> dict:
    """How many decisions is this model one rounding error away from reversing?

    Pairwise accuracy is `mean(margin > 0)` — a step function of the fitted
    weights. Two runs of the same fit that agree on every weight to five
    decimal places can still disagree on the accuracy, if one pair happens to
    sit on the boundary. That is not instability in the model; it is the
    metric quantising a continuous quantity, and it is invisible unless
    somebody reports the size of the boundary population.

    So it is reported. `min_abs_margin` is the closest call the model made, and
    the band counts say how many pairs would change side under a perturbation
    of a given size. A model whose accuracy rests on twenty near-ties is making
    a much weaker claim than one whose smallest margin is comfortably large,
    and the accuracy alone cannot tell them apart.
    """
    a = np.abs(np.asarray(margins, dtype=float))
    return {
        "n": int(a.size),
        "resolution": 1.0 / a.size if a.size else None,
        "min_abs_margin": float(a.min()) if a.size else None,
        "median_abs_margin": float(np.median(a)) if a.size else None,
        "pairs_within": {f"{b:g}": int((a < b).sum()) for b in bands},
    }


def confound_report(model: RewardModel, pairs, tolerance: int = 5) -> dict:
    """How much of the model's accuracy survives when length cannot help."""
    lens_c = np.array([len(p.chosen.split()) for p in pairs], dtype=float)
    lens_r = np.array([len(p.rejected.split()) for p in pairs], dtype=float)
    m = model.margins(pairs)
    dl = lens_c - lens_r
    matched = length_matched(pairs, tolerance)
    m_matched = model.margins(matched) if matched else np.array([])
    from scipy import stats
    return {
        "accuracy_all": model.accuracy(pairs),
        "length_only_baseline": length_only_accuracy(pairs),
        "margin_vs_length_delta_spearman": float(stats.spearmanr(m, dl).statistic),
        "length_matched": {
            "tolerance_words": tolerance,
            "n_pairs": len(matched),
            "share_of_corpus": len(matched) / len(pairs),
            "accuracy": model.accuracy(matched) if matched else None,
            "length_only_baseline": (length_only_accuracy(matched)["accuracy"]
                                     if matched else None),
            # The boundary population. One pair of 458 sits at |margin| 7.4e-04
            # and is the single decision that differs between the platforms this
            # was run on; everything else clears 2.8e-03. See README,
            # "Reproducibility".
            "indifference": indifference(m_matched),
        },
        "indifference_all": indifference(m),
        "reward_vs_length_spearman": float(stats.spearmanr(
            np.concatenate([model.score([p.chosen for p in pairs]),
                            model.score([p.rejected for p in pairs])]),
            np.concatenate([lens_c, lens_r])).statistic),
    }
