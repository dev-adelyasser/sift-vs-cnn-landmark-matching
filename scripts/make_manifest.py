"""Create references.csv and queries.csv for a dataset folder.

    python scripts/make_manifest.py --root data/own_landmarks --refs references --queries queries

Labels come from the parent folder name (one folder per landmark / book, the default), from the
file name (--label-from stem), or from a regex on the file name stem (first capture group), e.g.
--label-regex "^(\\d+)" so that 012.jpg and 012_iphone.jpg share the label 012.

Distractors (--distractors DIR ...) are reference images that no query belongs to, e.g. the CD / DVD
covers of SMVS next to the book covers. Queries in a folder whose name is not a reference label
(e.g. queries/__unknown__/x.jpg) are "unknown" queries for the open-set experiment.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def label_for(path: Path, base: Path, label_from: str, regex):
    if regex is not None:
        m = regex.search(path.stem)
        return m.group(1) if m else None
    if label_from == "stem":
        return path.stem
    return path.parent.name if path.parent != base else None        # "parent"


def collect(root: Path, subdirs, label_from, regex, distractor=False):
    rows = []
    for sub in subdirs:
        base = root / sub
        if not base.is_dir():
            sys.exit(f"folder not found: {base}")
        for p in sorted(base.rglob("*")):
            if p.suffix.lower() not in EXTS:
                continue
            rel = p.relative_to(root).with_suffix("").as_posix()
            label = f"distractor::{rel}" if distractor else label_for(p, base, label_from, regex)
            if label is None:
                print(f"skipped (no label): {p}", file=sys.stderr)
                continue
            rows.append({"path": p.relative_to(root).as_posix(), "label": label})
    return pd.DataFrame(rows, columns=["path", "label"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset folder")
    ap.add_argument("--refs", nargs="+", default=["references"], help="reference image folders under --root")
    ap.add_argument("--queries", nargs="+", default=["queries"], help="query image folders under --root")
    ap.add_argument("--distractors", nargs="*", default=[], help="extra reference folders without queries")
    ap.add_argument("--label-from", choices=["parent", "stem"], default="parent")
    ap.add_argument("--label-regex", help="regex whose first group is the label, applied to the file name stem")
    a = ap.parse_args()

    root = Path(a.root)
    regex = re.compile(a.label_regex) if a.label_regex else None
    refs = pd.concat([collect(root, a.refs, a.label_from, regex),
                      collect(root, a.distractors, a.label_from, regex, distractor=True)], ignore_index=True)
    queries = collect(root, a.queries, a.label_from, regex)
    old = root / "queries.csv"
    if old.exists():                            # keep condition tags that were added by hand
        prev = pd.read_csv(old, dtype=str)
        tags = [c for c in prev.columns if c not in ("path", "label")]
        if tags:
            queries = queries.merge(prev[["path"] + tags].drop_duplicates("path"), on="path", how="left")
            print(f"kept the columns {tags} of the existing queries.csv")
    refs.to_csv(root / "references.csv", index=False)
    queries.to_csv(root / "queries.csv", index=False)

    unknown = ~queries["label"].isin(set(refs["label"]))
    print(f"references.csv: {len(refs)} images, {refs['label'].nunique()} labels")
    print(f"queries.csv:    {len(queries)} images, {int(unknown.sum())} unknown (label not in references)")
    if len(queries) and unknown.all():
        print("warning: no query label matches a reference label - check --label-from / --label-regex",
              file=sys.stderr)


if __name__ == "__main__":
    main()
