"""E2 robustness set: real photos as flat "posters", re-photographed by a simulated camera.

    python scripts/make_controlled.py --source data/gldv2_scale --out data/controlled

Takes 60 clean images as references and renders each of them into a cluttered scene, changing ONE
condition at a time (rotation, tilt, scale, brightness, blur, occlusion), so every drop in accuracy has a
known cause. The images are real, the condition is simulated: this is a controlled test of planar matching
and not a replacement for phone photos. Tags go to queries.csv: condition, level.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_image  # noqa: E402

LEVELS = {"rotation (deg)": [30, 60, 90, 180], "tilt (deg)": [30, 45, 60, 70], "scale": [0.7, 0.5, 0.35, 0.25],
          "brightness": [0.5, 0.25, 0.12, 0.06], "blur (px)": [1, 2, 4, 8], "occlusion (%)": [20, 40, 60, 80]}
SIZE = 800                                                       # side of the square scene in pixels


def render(ref, background, rng, rotation=0.0, tilt=0.0, scale=1.0, brightness=1.0, blur=0.0, occlusion=0.0,
           occluder=None):
    """The reference as a plane seen by a pinhole camera, over a background photo."""
    h, w = ref.shape[:2]
    k = 0.75 * SIZE / np.hypot(h, w) * scale
    corners = np.array([[-w, -h], [w, -h], [w, h], [-w, h]], float) / 2 * k
    a, t, f = np.deg2rad(rotation), np.deg2rad(tilt), 1.2 * SIZE
    x, y = corners @ [np.cos(a), -np.sin(a)], corners @ [np.sin(a), np.cos(a)]
    X, Z = x * np.cos(t), f + x * np.sin(t)
    dst = np.stack([f * X / Z, f * y / Z], 1) + SIZE / 2
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    scene = cv2.resize(background, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    # shrink first when the plane gets small, so that the warp does not alias
    s = min(1.0, max(k * 1.5, 0.05))
    small = cv2.resize(ref, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    Hs = H @ np.diag([w / small.shape[1], h / small.shape[0], 1.0])
    out = cv2.warpPerspective(small, Hs, (SIZE, SIZE), dst=scene.copy(), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_TRANSPARENT)
    if occlusion:                                                # cover this share of the plane from one side
        side = rng.integers(4)
        q = occlusion / 100
        box = [[0, 0, w * q, h], [w * (1 - q), 0, w, h], [0, 0, w, h * q], [0, h * (1 - q), w, h]][side]
        x1, y1, x2, y2 = box
        poly = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]), H)[0]
        mask = np.zeros((SIZE, SIZE), np.uint8)
        cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 255)
        out[mask > 0] = cv2.resize(occluder, (SIZE, SIZE), interpolation=cv2.INTER_AREA)[mask > 0]
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    noisy = out.astype(np.float32) * brightness + rng.normal(0, 3, out.shape)     # sensor noise after exposure
    return np.clip(noisy, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="data/gldv2_scale", help="dataset whose distractor images are used")
    ap.add_argument("--out", default="data/controlled")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng, src, out = np.random.default_rng(a.seed), Path(a.source), Path(a.out)
    pool = pd.read_csv(src / "references.csv", dtype=str)
    pool = pool[pool["label"].str.startswith("distractor::")]["path"].tolist()
    pick = rng.permutation(len(pool))
    refs, scenery = [pool[i] for i in pick[: a.n]], [pool[i] for i in pick[a.n: 3 * a.n]]
    (out / "references").mkdir(parents=True, exist_ok=True)
    (out / "queries").mkdir(exist_ok=True)
    rrows, qrows = [], []
    for i, p in enumerate(refs):
        ref = load_image(src / p, 800)
        cv2.imwrite(str(out / "references" / f"{i:03d}.jpg"), ref)
        rrows.append({"path": f"references/{i:03d}.jpg", "label": f"{i:03d}"})
        bg, occ = load_image(src / scenery[i]), load_image(src / scenery[a.n + i])
        for cond, level in [("none", 0)] + [(c, v) for c, vs in LEVELS.items() for v in vs]:
            kw = {} if cond == "none" else {cond.split(" (")[0]: level}
            name = f"queries/{i:03d}_{cond.split(' (')[0]}_{level}.jpg"
            cv2.imwrite(str(out / name), render(ref, bg, rng, occluder=occ, **kw))
            qrows.append({"path": name, "label": f"{i:03d}", "condition": cond, "level": f"{cond}={level}"})
    pd.DataFrame(rrows).to_csv(out / "references.csv", index=False)
    pd.DataFrame(qrows).to_csv(out / "queries.csv", index=False)
    print(f"{len(rrows)} references, {len(qrows)} queries in {out}")


if __name__ == "__main__":
    main()
