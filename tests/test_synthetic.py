"""Smoke tests on synthetic images - no datasets and no torch needed.

    python tests/test_synthetic.py        (or: pytest tests/)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import classical, metrics, run_eval  # noqa: E402


def make_cover(seed, h=640, w=480):
    """A random textured 'book cover': colour field, rectangles and text."""
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 255, (h // 16, w // 16, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(40):
        x, y = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 60))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(20, 120)), y + int(rng.integers(20, 120))),
                      tuple(int(c) for c in rng.integers(0, 255, 3)), int(rng.integers(1, 4)))
    for _ in range(12):
        txt = "".join(chr(int(c)) for c in rng.integers(65, 91, 6))
        cv2.putText(img, txt, (int(rng.integers(0, w - 150)), int(rng.integers(30, h - 10))),
                    cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.6, 1.4)),
                    tuple(int(c) for c in rng.integers(0, 255, 3)), 2, cv2.LINE_AA)
    return np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)


def make_query(cover, seed, size=(720, 960)):
    """The cover on a cluttered background with rotation, perspective, blur and a brightness change.

    Returns (image, 4 corner points of the cover in the image)."""
    rng = np.random.default_rng(1000 + seed)
    h, w = cover.shape[:2]
    H0, W0 = size
    bg = cv2.resize(rng.integers(0, 255, (H0 // 24, W0 // 24, 3), dtype=np.uint8), (W0, H0), interpolation=cv2.INTER_CUBIC)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    k = rng.uniform(0.6, 0.85) * min(H0 / h, W0 / w)
    ang = np.deg2rad(rng.uniform(-30, 30))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = ((src - [w / 2, h / 2]) * k) @ R.T + [W0 / 2, H0 / 2]
    dst = (dst + rng.uniform(-0.04, 0.04, dst.shape) * [w * k, h * k]).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(cover, M, (W0, H0), dst=bg.copy(), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_TRANSPARENT)
    img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.7, 1.3), beta=rng.uniform(-25, 25))
    return cv2.GaussianBlur(img, (0, 0), 1.2), dst


def _top1_rate(kind, n=6, **kw):
    covers = [make_cover(i) for i in range(n)]
    refs = [classical.extract(c, kind) for c in covers]
    hits = 0
    for i, c in enumerate(covers):
        scores = classical.score_query(classical.extract(make_query(c, i)[0], kind), refs, kind, **kw)
        hits += int(scores.argmax() == i and scores[i] >= 15)
    return hits / n


def test_sift_recovers_the_homography():
    cover = make_cover(0)
    query, quad = make_query(cover, 0)
    _, _, res = classical.match_images(query, cover, "sift")
    assert res.inliers >= 40, res.inliers
    corners = np.float32([[0, 0], [480, 0], [480, 640], [0, 640]]).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(corners, res.H).reshape(-1, 2)
    assert np.abs(proj - quad).max() < 8.0, np.abs(proj - quad).max()      # reference -> query direction


def test_sift_ranks_the_true_cover_first():
    assert _top1_rate("sift") == 1.0
    assert _top1_rate("sift", backend="flann") == 1.0


def test_orb_ranks_the_true_cover_first():
    assert _top1_rate("orb") >= 0.8


def test_fundamental_matrix_verification():
    cover = make_cover(1)
    query, _ = make_query(cover, 1)
    _, _, res = classical.match_images(query, cover, "sift", model="fundamental")
    assert res.inliers >= 20, res.inliers


def test_unrelated_images_get_few_inliers():
    a, b = make_cover(2), make_cover(3)
    _, _, res = classical.match_images(make_query(a, 2)[0], b, "sift")
    assert res.inliers < 15, res.inliers


def test_metrics_ties_are_pessimistic():
    s = np.zeros((3, 4))                                   # every label ties with every other
    out = metrics.summarize(s, list("abcd"), ["a", "b", "c"])
    assert out["recall@1"] == 0.0 and out["recall@5"] == 1.0


def test_metrics_auroc_and_unknown_labels():
    assert metrics.auroc([0.9, 0.8], [0.1, 0.85]) == 0.75
    assert metrics.auroc([1.0], [1.0]) == 0.5
    scores = np.array([[0.9, 0.1], [0.2, 0.7], [0.3, 0.2]])
    out = metrics.summarize(scores, ["a", "b"], ["a", "b", "zzz"])      # "zzz" is not in the database
    assert out["n_unknown"] == 1 and out["top1"] == 1.0 and out["auroc_known_vs_unknown"] == 1.0


def test_manifest_and_eval_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ds = tmp / "toy"
        for i in range(6):
            (ds / "references" / f"cover{i}").mkdir(parents=True)
            (ds / "queries" / f"cover{i}").mkdir(parents=True)
            cover = make_cover(i)
            cv2.imwrite(str(ds / "references" / f"cover{i}" / "ref.jpg"), cover)
            cv2.imwrite(str(ds / "queries" / f"cover{i}" / "q.jpg"), make_query(cover, i)[0])
        (ds / "queries" / "__unknown__").mkdir()
        for j in range(3):
            cv2.imwrite(str(ds / "queries" / "__unknown__" / f"u{j}.jpg"), make_query(make_cover(100 + j), 100 + j)[0])

        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_manifest.py"), "--root", str(ds)], check=True)
        qcsv = pd.read_csv(ds / "queries.csv", dtype={"label": str})
        qcsv["lighting"] = ["day", "night"] * (len(qcsv) // 2) + ["day"] * (len(qcsv) % 2)
        qcsv.to_csv(ds / "queries.csv", index=False)

        common = ["--dataset", str(ds), "--out", str(tmp / "results"), "--cache", str(tmp / "cache")]
        sift = run_eval.main(common + ["--method", "sift"])
        assert sift["n_unknown"] == 3 and sift["top1"] == 1.0, sift
        assert sift["auroc_known_vs_unknown"] > 0.9, sift
        assert sift["index_mb_per_1k_images"] > 0
        run_dir = tmp / "results" / "toy" / run_eval.run_name(run_eval.parse_args(common + ["--method", "sift"]))
        assert (run_dir / "per_query.csv").exists() and (run_dir / "by_tag.csv").exists()
        assert json.loads((run_dir / "metrics.json").read_text())["method"] == "sift"
        run_eval.main(common + ["--method", "sift"])                      # second run: feature cache hits
        for method in ("orb", "hsv", "random"):
            m = run_eval.main(common + ["--method", method])
            assert 0.0 <= m["top1"] <= 1.0


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
