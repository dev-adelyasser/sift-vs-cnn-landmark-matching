"""Dataset manifests and image loading.

A dataset is a folder with two CSV manifests:

    <dataset>/references.csv   path,label
    <dataset>/queries.csv      path,label[,x1,y1,x2,y2][,<tag columns>...]

`path` is relative to the dataset folder. Extra query columns (viewpoint, lighting,
phone, ...) are condition tags and drive the per-condition breakdown. A query whose
label does not occur in references.csv is "unknown" (open-set rejection, experiment E5).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BBOX_COLS = ["x1", "y1", "x2", "y2"]
RESERVED = {"path", "label", *BBOX_COLS}


@dataclass
class Dataset:
    root: Path
    refs: pd.DataFrame
    queries: pd.DataFrame

    @property
    def name(self) -> str:
        return self.root.resolve().name

    @property
    def tag_columns(self) -> list:
        return [c for c in self.queries.columns if c not in RESERVED]

    @property
    def known_mask(self) -> np.ndarray:
        """True for queries whose item is in the reference database."""
        return self.queries["label"].isin(set(self.refs["label"])).to_numpy()

    def ref_path(self, i: int) -> Path:
        return self.root / self.refs["path"].iloc[i]

    def query_path(self, i: int) -> Path:
        return self.root / self.queries["path"].iloc[i]

    def query_bbox(self, i: int):
        """(x1, y1, x2, y2) when the manifest has bbox columns with values, else None."""
        if not all(c in self.queries.columns for c in BBOX_COLS):
            return None
        vals = [self.queries[c].iloc[i] for c in BBOX_COLS]
        if any(pd.isna(v) for v in vals):
            return None
        return tuple(int(round(float(v))) for v in vals)

    def missing_files(self) -> list:
        paths = list(self.refs["path"]) + list(self.queries["path"])
        return [p for p in paths if not (self.root / p).exists()]


def load_dataset(root, n_refs=None, max_queries=None, seed=0) -> Dataset:
    """Load the manifests.

    n_refs       database size for scaling experiments: every reference that is a true match for some
                 query is kept, the rest is filled up with random distractors (so the DB can end up
                 larger than n_refs when there are many positives).
    max_queries  random subset of the queries, for quick tests.
    """
    root = Path(root)
    refs = pd.read_csv(root / "references.csv", dtype={"label": str})
    queries = pd.read_csv(root / "queries.csv", dtype={"label": str})
    if max_queries is not None and max_queries < len(queries):
        queries = queries.sample(n=max_queries, random_state=seed).sort_index()
    if n_refs is not None:
        positive = refs["label"].isin(set(queries["label"]))
        rest = refs[~positive].sample(frac=1.0, random_state=seed)
        refs = pd.concat([refs[positive], rest.head(max(0, n_refs - int(positive.sum())))]).sort_index()
    return Dataset(root, refs.reset_index(drop=True), queries.reset_index(drop=True))


def load_image(path, max_side=None, bbox=None) -> np.ndarray:
    """BGR uint8 image (OpenCV applies the EXIF orientation of phone photos).

    Optionally crop to bbox = (x1, y1, x2, y2), then downscale so the longer side is at most
    max_side. Never upscales.
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        img = img[max(0, y1):y2, max(0, x1):x2]
    return downscale(img, max_side)


def downscale(img, max_side=None) -> np.ndarray:
    h, w = img.shape[:2]
    if max_side and max_side < max(h, w):
        s = max_side / max(h, w)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return img
