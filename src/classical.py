"""Classical local-feature pipeline: SIFT / ORB keypoints -> Lowe ratio test -> RANSAC verification.

The score of a (query, reference) pair is its number of RANSAC inliers; reference images are
ranked by that score, so recognition needs no training.
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .data import load_image

MIN_MATCHES = {"homography": 4, "fundamental": 8}
DESC_DIM = {"sift": 128, "orb": 32}


@dataclass
class Features:
    xy: np.ndarray      # (N, 2) float32 keypoint positions in the (resized) image
    desc: np.ndarray    # (N, 128) uint8 for SIFT, (N, 32) uint8 for ORB
    shape: tuple        # (h, w) of the image the keypoints live in

    @property
    def nbytes(self) -> int:
        return int(self.xy.nbytes + self.desc.nbytes)

    def __len__(self) -> int:
        return len(self.xy)


@dataclass
class MatchResult:
    inliers: int = 0                 # RANSAC inliers = the similarity score
    n_good: int = 0                  # matches that passed the ratio test
    H: np.ndarray | None = None      # reference -> query homography (model="homography" only)
    ir: np.ndarray | None = None     # inlier indices into the reference keypoints
    iq: np.ndarray | None = None     # inlier indices into the query keypoints


# --------------------------------------------------------------------------- features
def extract(img_bgr, kind: str = "sift", nfeatures: int = 2000) -> Features:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if kind == "sift":
        det = cv2.SIFT_create(nfeatures=nfeatures)
    elif kind == "orb":
        det = cv2.ORB_create(nfeatures=nfeatures)
    else:
        raise ValueError(f"unknown feature type: {kind}")
    kps, desc = det.detectAndCompute(gray, None)
    if desc is None or len(kps) == 0:
        return Features(np.zeros((0, 2), np.float32), np.zeros((0, DESC_DIM[kind]), np.uint8), gray.shape[:2])
    xy = np.array([k.pt for k in kps], dtype=np.float32)
    if kind == "sift":
        # OpenCV's SIFT output is integer-valued in [0, 255]: uint8 is lossless and 4x smaller.
        desc = np.clip(np.rint(desc), 0, 255).astype(np.uint8)
    return Features(xy, np.ascontiguousarray(desc), gray.shape[:2])


def extract_cached(path, kind, nfeatures, max_side, bbox=None, cache_dir=None):
    """Features of an image file, cached on disk. Returns (features, seconds_spent, cache_hit)."""
    f = None
    if cache_dir is not None:
        stamp = f"{Path(path).resolve()}|{os.path.getmtime(path)}|{bbox}|{kind}|{nfeatures}|{max_side}"
        f = Path(cache_dir) / (hashlib.md5(stamp.encode()).hexdigest()[:20] + ".npz")
        if f.exists():
            with np.load(f) as z:
                return Features(z["xy"], z["desc"], tuple(int(v) for v in z["shape"])), 0.0, True
    t0 = time.perf_counter()
    feats = extract(load_image(path, max_side, bbox), kind, nfeatures)
    dt = time.perf_counter() - t0
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, xy=feats.xy, desc=feats.desc, shape=np.array(feats.shape))
    return feats, dt, False


# --------------------------------------------------------------------------- matching
class QueryMatcher:
    """Matches many reference images against ONE query; the query descriptors are indexed once.

    SIFT uses L2 distance (exact brute force by default, approximate FLANN kd-trees with
    backend="flann"), ORB uses Hamming distance with brute force. Matches go reference -> query.
    """

    def __init__(self, q: Features, kind: str = "sift", backend: str = "bf"):
        self.kind = kind
        self.ok = len(q) >= 2
        self._m = self._dq = None
        if not self.ok:
            return
        if kind == "orb":
            self._m, self._dq = cv2.BFMatcher(cv2.NORM_HAMMING), q.desc
        elif backend == "flann":
            self._m = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
            self._m.add([q.desc.astype(np.float32)])
            self._m.train()
        else:
            self._m, self._dq = cv2.BFMatcher(cv2.NORM_L2), q.desc.astype(np.float32)

    def match(self, r: Features, ratio: float = 0.8):
        """Lowe ratio-test matches. Returns index arrays (into r, into q)."""
        empty = np.empty(0, dtype=np.int64)
        if not self.ok or len(r) < 2:
            return empty, empty
        dr = r.desc if self.kind == "orb" else r.desc.astype(np.float32)
        knn = self._m.knnMatch(dr, k=2) if self._dq is None else self._m.knnMatch(dr, self._dq, k=2)
        ir, iq = [], []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                ir.append(pair[0].queryIdx)
                iq.append(pair[0].trainIdx)
        return np.asarray(ir, dtype=np.int64), np.asarray(iq, dtype=np.int64)


def verify(r: Features, q: Features, ir, iq, model="homography", thresh=4.0,
           confidence=0.995, max_iters=2000) -> MatchResult:
    """Geometric verification of ratio-test matches with RANSAC.

    homography   planar objects (book covers, facades)       -> H maps reference to query
    fundamental  general 3D scenes (landmarks, wide baselines)
    thresh is the inlier threshold in pixels.
    """
    n = len(ir)
    if n < MIN_MATCHES[model]:
        return MatchResult(0, n)
    src, dst = r.xy[ir], q.xy[iq]
    if model == "homography":
        M, mask = cv2.findHomography(src, dst, cv2.RANSAC, thresh, maxIters=max_iters, confidence=confidence)
    elif model == "fundamental":
        M, mask = cv2.findFundamentalMat(src, dst, method=cv2.FM_RANSAC, ransacReprojThreshold=thresh,
                                         confidence=confidence, maxIters=max_iters)
    else:
        raise ValueError(f"unknown model: {model}")
    if M is None or mask is None:
        return MatchResult(0, n)
    keep = mask.ravel().astype(bool)
    return MatchResult(int(keep.sum()), n, M if model == "homography" else None, ir[keep], iq[keep])


def score_query(q: Features, refs: list, kind="sift", ratio=0.8, model="homography",
                thresh=4.0, backend="bf") -> np.ndarray:
    """RANSAC-inlier score of the query against every reference (ties broken by #ratio-test matches)."""
    qm = QueryMatcher(q, kind, backend)
    out = np.zeros(len(refs), dtype=np.float64)
    for i, r in enumerate(refs):
        ir, iq = qm.match(r, ratio)
        res = verify(r, q, ir, iq, model, thresh)
        out[i] = res.inliers + 1e-6 * res.n_good
    return out


def match_images(query_bgr, ref_bgr, kind="sift", nfeatures=2000, ratio=0.8, model="homography",
                 thresh=4.0, backend="bf"):
    """Match two images. Returns (query features, reference features, MatchResult)."""
    q, r = extract(query_bgr, kind, nfeatures), extract(ref_bgr, kind, nfeatures)
    ir, iq = QueryMatcher(q, kind, backend).match(r, ratio)
    return q, r, verify(r, q, ir, iq, model, thresh)


# --------------------------------------------------------------------------- visualisation
def draw_overlay(query_bgr, ref_hw, H, color=(0, 255, 0), thickness=3):
    """Outline of the reference image projected into the query with the homography."""
    out = query_bgr.copy()
    if H is None:
        return out
    h, w = ref_hw
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    pts = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    pts = np.clip(np.round(pts), -1e5, 1e5).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [pts], True, color, thickness, cv2.LINE_AA)
    return out


def draw_matches(ref_bgr, r: Features, query_bgr, q: Features, ir, iq, max_lines=80, color=(0, 255, 0)):
    """Reference and query side by side with lines between (a sample of) the inlier matches."""
    h = max(ref_bgr.shape[0], query_bgr.shape[0])
    canvas = np.zeros((h, ref_bgr.shape[1] + query_bgr.shape[1], 3), np.uint8)
    canvas[: ref_bgr.shape[0], : ref_bgr.shape[1]] = ref_bgr
    canvas[: query_bgr.shape[0], ref_bgr.shape[1]:] = query_bgr
    off = ref_bgr.shape[1]
    if ir is not None and len(ir):
        for k in np.linspace(0, len(ir) - 1, min(len(ir), max_lines)).astype(int):
            x1, y1 = r.xy[ir[k]]
            x2, y2 = q.xy[iq[k]]
            cv2.line(canvas, (int(round(x1)), int(round(y1))), (int(round(x2)) + off, int(round(y2))),
                     color, 1, cv2.LINE_AA)
    return canvas
