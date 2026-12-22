"""Manifests for ROxford5k / RParis6k from the official ground-truth pickle.

    python scripts/prepare_revisitop.py --root data/roxford5k --gnd gnd_roxford5k.pkl --images jpg

Every database image gets its own label, because the ground truth is a list of positives per query. The
order of references.csv and queries.csv is the order of imlist / qimlist, which src.revisitop relies on.
"""
import argparse
import pickle
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--gnd", required=True, help="pickle file, relative to --root")
    ap.add_argument("--images", default="jpg", help="image folder, relative to --root")
    a = ap.parse_args()
    root = Path(a.root)
    with open(root / a.gnd, "rb") as fh:
        g = pickle.load(fh)
    pd.DataFrame({"path": [f"{a.images}/{n}.jpg" for n in g["imlist"]], "label": [f"db::{n}" for n in g["imlist"]]}
                 ).to_csv(root / "references.csv", index=False)
    box = [q["bbx"] for q in g["gnd"]]
    pd.DataFrame({"path": [f"{a.images}/{n}.jpg" for n in g["qimlist"]], "label": [f"query::{n}" for n in g["qimlist"]],
                  **{c: [b[i] for b in box] for i, c in enumerate(["x1", "y1", "x2", "y2"])}}
                 ).to_csv(root / "queries.csv", index=False)
    print(f"{len(g['imlist'])} database images, {len(g['qimlist'])} queries")


if __name__ == "__main__":
    main()
