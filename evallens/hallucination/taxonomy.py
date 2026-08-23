"""
taxonomy.py — cluster the failures, then check the clusters against ground truth.

Error taxonomies in ML write-ups are usually asserted: someone reads fifty
failures, names five categories, and the categories are never tested. This one
can be tested, because RAGTruth's annotators already typed every hallucination
into four published categories. So the clustering runs blind and the result is
scored against that labelling — cluster purity, and whether the discovered
structure recovers the human one or cuts across it.

Both answers are informative. Recovering it says the taxonomy is latent in the
text and can be produced automatically on a corpus that has no annotations.
Cutting across it says the human categories encode something the surface form
does not carry — which is a finding about the taxonomy, not a failure of the
method.

Representation
--------------
TF-IDF over character and word n-grams, reduced by truncated SVD. That is
latent semantic analysis: a real learned representation, computable on a CPU
with no model weights. A sentence-transformer would very likely do better and
the interface takes one — `embed_fn` — so the study can be re-run with neural
embeddings wherever they can be loaded. What is reported is what was measured.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer


def lsa_embed(texts: list[str], n_components: int = 64, seed: int = 20260823):
    """TF-IDF -> SVD -> L2. Classical, cheap, and honestly labelled as classical."""
    n_components = max(2, min(n_components, max(2, len(texts) - 1)))
    pipe = make_pipeline(
        TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.6,
                        ngram_range=(1, 2), stop_words="english"),
        TruncatedSVD(n_components=n_components, random_state=seed),
        Normalizer(copy=False),
    )
    return pipe.fit_transform(texts), pipe


def cluster(X, k: int, seed: int = 20260823):
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    return km.fit_predict(X), km


def choose_k(X, candidates=(3, 4, 5, 6, 8, 10, 12), seed: int = 20260823) -> dict:
    """Silhouette sweep. Reported in full, because picking k by eye then
    claiming the clusters are natural is how a taxonomy becomes decoration."""
    rows = []
    for k in candidates:
        if k >= len(X):
            continue
        labels, _ = cluster(X, k, seed)
        rows.append({"k": k, "silhouette": float(silhouette_score(X, labels))})
    best = max(rows, key=lambda r: r["silhouette"]) if rows else None
    return {"sweep": rows, "best_k": best["k"] if best else None}


def purity(labels, truth) -> dict:
    """Cluster purity against a reference labelling, plus ARI and NMI.

    Purity alone is gameable by using many clusters, so it is reported with
    the cluster count and beside two chance-corrected measures.
    """
    labels = np.asarray(labels)
    truth = np.asarray(truth)
    total, correct = 0, 0
    per_cluster = {}
    for c in np.unique(labels):
        m = labels == c
        vals, counts = np.unique(truth[m], return_counts=True)
        correct += counts.max()
        total += m.sum()
        per_cluster[int(c)] = {
            "n": int(m.sum()),
            "dominant_label": str(vals[counts.argmax()]),
            "purity": float(counts.max() / m.sum()),
            "distribution": {str(v): int(n) for v, n in zip(vals, counts)},
        }
    # The number purity must beat: always guessing the most common label.
    _, tc = np.unique(truth, return_counts=True)
    return {
        "overall_purity": float(correct / total) if total else 0.0,
        "majority_baseline": float(tc.max() / tc.sum()),
        "adjusted_rand": float(adjusted_rand_score(truth, labels)),
        "normalized_mutual_info": float(normalized_mutual_info_score(truth, labels)),
        "n_clusters": int(len(np.unique(labels))),
        "per_cluster": per_cluster,
    }


def label_clusters(texts: list[str], labels, top_n: int = 8) -> dict:
    """c-TF-IDF: terms that distinguish a cluster from the rest of the corpus."""
    labels = np.asarray(labels)
    vec = TfidfVectorizer(min_df=2, max_df=0.7, ngram_range=(1, 2),
                          stop_words="english")
    X = vec.fit_transform(texts)
    terms = np.asarray(vec.get_feature_names_out())
    out = {}
    for c in np.unique(labels):
        m = labels == c
        mean_in = np.asarray(X[m].mean(axis=0)).ravel()
        mean_out = np.asarray(X[~m].mean(axis=0)).ravel() if (~m).any() else 0.0
        lift = mean_in - mean_out
        idx = np.argsort(-lift)[:top_n]
        out[int(c)] = {"n": int(m.sum()),
                       "terms": [str(t) for t in terms[idx]],
                       "examples": [texts[i][:160] for i in np.flatnonzero(m)[:3]]}
    return out
