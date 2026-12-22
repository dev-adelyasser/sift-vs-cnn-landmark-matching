"""mAP and mP@10 on Revisited Oxford / Paris (Radenovic et al., CVPR 2018), Easy / Medium / Hard protocols.

    python -m src.revisitop --gnd data/roxford5k/gnd_roxford5k.pkl --scores results/roxford5k/<run>/scores.npy

`compute_ap` and the junk handling follow the authors' evaluate.py
(https://github.com/filipradenovic/revisitop): average precision is the trapezoid area under the
precision-recall curve, junk images are removed from the ranking, and queries without positives are skipped.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

PROTOCOLS = {"E": (["easy"], ["junk", "hard"]), "M": (["easy", "hard"], ["junk"]), "H": (["hard"], ["junk", "easy"])}


def compute_ap(ranks, n_pos: int) -> float:
    """ranks: sorted zero-based positions of the positives in the (junk-free) ranking."""
    ap = 0.0
    for j, r in enumerate(ranks):
        p0 = 1.0 if r == 0 else j / r
        ap += (p0 + (j + 1) / (r + 1)) / (2.0 * n_pos)
    return ap


def evaluate(scores: np.ndarray, gnd: list) -> dict:
    """scores (n_queries, n_database), higher is better; gnd = pickle['gnd'] in the same query order."""
    if len(scores) != len(gnd):
        raise ValueError(f"{len(scores)} score rows but {len(gnd)} ground-truth queries")
    order = np.argsort(-scores, axis=1, kind="stable")
    out = {}
    for name, (pos_keys, junk_keys) in PROTOCOLS.items():
        aps, p10 = [], []
        for ranking, g in zip(order, gnd):
            pos = np.concatenate([np.asarray(g[k], int) for k in pos_keys])
            if len(pos) == 0:
                continue
            junk = np.concatenate([np.asarray(g[k], int) for k in junk_keys])
            hit = np.isin(ranking[~np.isin(ranking, junk)], pos)
            where = np.flatnonzero(hit)
            aps.append(compute_ap(where, len(pos)))
            k = min(where.max() + 1, 10)                      # as in the official code
            p10.append(hit[:k].sum() / k)
        out[f"mAP_{name}"], out[f"mP@10_{name}"] = float(np.mean(aps)), float(np.mean(p10))
    return out


def load_gnd(path) -> dict:
    with open(path, "rb") as fh:                              # only open the official file: pickle runs code
        return pickle.load(fh)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gnd", required=True)
    p.add_argument("--scores", required=True, help="scores.npy written by src.run_eval")
    a = p.parse_args(argv)
    m = evaluate(np.load(a.scores), load_gnd(a.gnd)["gnd"])
    print("  ".join(f"{k}={100 * v:.2f}" for k, v in m.items()))
    (Path(a.scores).parent / "map.json").write_text(json.dumps(m, indent=2))
    return m


if __name__ == "__main__":
    main()
