"""Naive baselines: random ranking and HSV colour-histogram matching."""
from __future__ import annotations

import cv2
import numpy as np


def random_scores(n_queries: int, n_refs: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((n_queries, n_refs))


def hsv_hist(img_bgr, bins=(8, 8, 8)) -> np.ndarray:
    """L1-normalised 3-D HSV histogram, flattened."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256]).ravel()
    return h / max(float(h.sum()), 1e-12)


def hsv_scores(hist_q: np.ndarray, hist_r: np.ndarray) -> np.ndarray:
    """Bhattacharyya coefficient between all query / reference histograms (1 = identical)."""
    return np.sqrt(hist_q) @ np.sqrt(hist_r).T
