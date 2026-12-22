"""Demo of the classical pipeline: query photo in -> best match, keypoint matches and homography overlay out.

    python -m src.demo --dataset data/own_landmarks --query my_photo.jpg --method sift --top 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from . import classical
from .data import load_dataset, load_image


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="folder with references.csv")
    p.add_argument("--query", required=True, help="path to the query photo")
    p.add_argument("--method", choices=["sift", "orb"], default="sift")
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--nfeatures", type=int, default=2000)
    p.add_argument("--max-side", type=int, default=1024)
    p.add_argument("--ratio", type=float, default=0.8)
    p.add_argument("--ransac-thresh", type=float, default=4.0)
    p.add_argument("--model", choices=["homography", "fundamental"], default="homography")
    p.add_argument("--min-inliers", type=int, default=15, help="fewer inliers than this -> answer 'unknown'")
    p.add_argument("--cache", default=".cache")
    p.add_argument("--out-dir", default="demo_out")
    a = p.parse_args(argv)

    ds = load_dataset(a.dataset)
    cache = Path(a.cache) / "features"
    refs = [classical.extract_cached(ds.ref_path(i), a.method, a.nfeatures, a.max_side, None, cache)[0]
            for i in range(len(ds.refs))]
    qimg = load_image(a.query, a.max_side)
    q = classical.extract(qimg, a.method, a.nfeatures)
    scores = classical.score_query(q, refs, a.method, a.ratio, a.model, a.ransac_thresh)

    order = np.argsort(-scores)[: a.top]
    print("rank  inliers  label  (reference image)")
    for rank, i in enumerate(order, 1):
        print(f"{rank:>4}  {int(scores[i]):>7}  {ds.refs['label'].iloc[i]}  ({ds.refs['path'].iloc[i]})")

    best = int(order[0])
    r = refs[best]
    ir, iq = classical.QueryMatcher(q, a.method).match(r, a.ratio)
    res = classical.verify(r, q, ir, iq, a.model, a.ransac_thresh)
    verdict = ds.refs["label"].iloc[best] if res.inliers >= a.min_inliers else "unknown"
    print(f"\nanswer: {verdict}  ({res.inliers} RANSAC inliers, threshold {a.min_inliers})")

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rimg = load_image(ds.ref_path(best), a.max_side)
    cv2.imwrite(str(out / "matches.jpg"), classical.draw_matches(rimg, r, qimg, q, res.ir, res.iq))
    if res.H is not None:
        cv2.imwrite(str(out / "overlay.jpg"), classical.draw_overlay(qimg, r.shape, res.H))
    print(f"images written to {out}/")


if __name__ == "__main__":
    main()
