"""Retrieval metrics.

Ties are resolved pessimistically: a label that ties with the true label counts as ranked above it,
so a method that returns all-equal scores (e.g. zero RANSAC inliers everywhere) cannot look good.
"""
from __future__ import annotations

import numpy as np


def aggregate_by_label(scores: np.ndarray, ref_labels: list):
    """Max-pool image scores into label scores (a label scores as its best-matching reference).

    scores (n_queries, n_refs) -> (label_scores (n_queries, n_labels), sorted label list)
    """
    labels = sorted(set(ref_labels))
    groups = {l: [] for l in labels}
    for j, l in enumerate(ref_labels):
        groups[l].append(j)
    out = np.empty((scores.shape[0], len(labels)), dtype=scores.dtype)
    for k, l in enumerate(labels):
        out[:, k] = scores[:, groups[l]].max(axis=1)
    return out, labels


def rank_of_truth(label_scores: np.ndarray, labels: list, true_labels: list) -> np.ndarray:
    """1-based rank of each query's true label (inf when that label is not in the database)."""
    idx = {l: i for i, l in enumerate(labels)}
    ranks = np.full(len(true_labels), np.inf)
    for q, t in enumerate(true_labels):
        j = idx.get(t)
        if j is not None:
            ranks[q] = np.sum(label_scores[q] >= label_scores[q, j])   # includes the label itself
    return ranks


def auroc(pos, neg) -> float:
    """P(score of a random positive > score of a random negative); ties count 1/2."""
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    neg_sorted = np.sort(neg)
    lt = np.searchsorted(neg_sorted, pos, side="left")
    le = np.searchsorted(neg_sorted, pos, side="right")
    return float((lt.sum() + 0.5 * (le - lt).sum()) / (len(pos) * len(neg)))


def summarize(label_scores: np.ndarray, labels: list, true_labels: list, ks=(1, 5)) -> dict:
    ranks = rank_of_truth(label_scores, labels, true_labels)
    known = np.isfinite(ranks)
    out = {"n_queries": len(true_labels), "n_known": int(known.sum()),
           "n_unknown": int((~known).sum()), "n_labels": len(labels)}
    if known.any():
        for k in ks:
            out[f"recall@{k}"] = float((ranks[known] <= k).mean())
        out["top1"] = out["recall@1"]
        out["mrr"] = float((1.0 / ranks[known]).mean())
    if known.any() and (~known).any():
        top = label_scores.max(axis=1)        # confidence = score of the best label
        out["auroc_known_vs_unknown"] = auroc(top[known], top[~known])
    return out
