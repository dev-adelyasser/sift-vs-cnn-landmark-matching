"""Book-cover test and dev sets from the Stanford Mobile Visual Search data.

    python scripts/prepare_smvs.py --smvs data/smvs_raw --out data

Expects one folder per category (book_covers, cd_covers, dvd_covers, ...), each with a `Reference` folder and
one folder per phone, where the reference and all photos of an item share the number in their file name
(Reference/012.jpg, Canon/012.jpg, ...). The script stops when the files do not look like that.

    smvs_books/      references = book covers + CD and DVD covers as distractors; queries = phone photos of
                     books (tag: phone) + photos of museum paintings as unknown queries
    smvs_books_dev/  20% of the titles, disjoint from smvs_books, for parameter tuning
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXTS = {".jpg", ".jpeg", ".png"}


def items(folder: Path, base: Path):
    rows = []
    for p in sorted(folder.rglob("*")):
        m = re.search(r"\d+", p.stem)
        if p.suffix.lower() in EXTS and m:
            rows.append({"path": "../" + p.relative_to(base).as_posix(), "item": int(m.group())})
    return pd.DataFrame(rows, columns=["path", "item"])


def category(root: Path, name: str, base: Path):
    folder = next((d for d in root.rglob("*") if d.is_dir() and d.name.lower() == name), None)
    if folder is None:
        sys.exit(f"no folder called {name} under {root}")
    ref = next((d for d in folder.iterdir() if d.is_dir() and d.name.lower().startswith("ref")), None)
    if ref is None:
        sys.exit(f"no Reference folder in {folder}")
    photos = [items(d, base).assign(phone=d.name) for d in sorted(folder.iterdir()) if d.is_dir() and d != ref]
    return items(ref, base), pd.concat(photos, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smvs", default="data/smvs_raw")
    ap.add_argument("--out", default="data")
    ap.add_argument("--dev-share", type=float, default=0.2)
    ap.add_argument("--unknown", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root, out = Path(a.smvs), Path(a.out)
    refs, photos = category(root, "book_covers", out)
    if refs["item"].duplicated().any() or not set(photos["item"]) <= set(refs["item"]):
        sys.exit("the numbers in the book file names do not pair photos with references; adapt items()")
    extra = pd.concat([category(root, c, out)[0].assign(label=lambda d, c=c: "distractor::" + c + "::" + d["item"].astype(str))
                       for c in ("cd_covers", "dvd_covers")])
    unknown = category(root, "museum_paintings", out)[1].sample(frac=1, random_state=a.seed)
    titles = np.random.default_rng(a.seed).permutation(refs["item"].unique())
    dev = set(titles[: round(a.dev_share * len(titles))].tolist())
    for name, keep, unk in (("smvs_books_dev", refs["item"].isin(dev), unknown.iloc[: a.unknown // 4]),
                            ("smvs_books", ~refs["item"].isin(dev), unknown.iloc[a.unknown // 4: a.unknown // 4 + a.unknown])):
        r = refs[keep].assign(label=lambda d: "book_" + d["item"].astype(str))
        q = photos[photos["item"].isin(set(r["item"]))].assign(label=lambda d: "book_" + d["item"].astype(str))
        (out / name).mkdir(parents=True, exist_ok=True)
        r = pd.concat([r, extra])[["path", "label"]]
        q = pd.concat([q, unk.assign(label="__unknown__")])[["path", "label", "phone"]]
        r.to_csv(out / name / "references.csv", index=False)
        q.to_csv(out / name / "queries.csv", index=False)
        print(f"{name}: {int(keep.sum())} titles + {len(extra)} distractors, {len(q)} queries ({len(unk)} unknown)")


if __name__ == "__main__":
    main()
