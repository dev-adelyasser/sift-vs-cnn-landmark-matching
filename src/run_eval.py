"""Evaluate one retrieval method on one dataset.

    python -m src.run_eval --dataset data/own_landmarks --method sift
    python -m src.run_eval --dataset data/own_landmarks --method dinov2 --device cuda

Writes results/<dataset>/<run>/ with metrics.json, per_query.csv, by_tag.csv and scores.npy
(the full query x reference score matrix, e.g. for the official ROxford/RParis evaluation).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines, classical, metrics
from .data import load_dataset, load_image

try:
    from tqdm import tqdm
except ImportError:                      # tqdm is optional
    def tqdm(x, **kwargs):
        return x

METHODS = ["sift", "orb", "resnet-gap", "resnet-gem", "dinov2", "hsv", "random"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="folder with references.csv and queries.csv")
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--out", default="results")
    p.add_argument("--cache", default=".cache", help="feature / embedding cache (delete it if you change images)")
    p.add_argument("--n-refs", type=int, help="database size; all true matches are kept, the rest are distractors")
    p.add_argument("--max-queries", type=int, help="random subset of the queries (quick tests)")
    p.add_argument("--seed", type=int, default=0)
    g = p.add_argument_group("SIFT / ORB / HSV")
    g.add_argument("--nfeatures", type=int, default=2000, help="keypoints per image")
    g.add_argument("--max-side", type=int, default=1024, help="downscale so the longer side is at most this")
    g.add_argument("--ratio", type=float, default=0.8, help="Lowe ratio-test threshold")
    g.add_argument("--ransac-thresh", type=float, default=4.0, help="RANSAC inlier threshold in pixels")
    g.add_argument("--model", choices=["homography", "fundamental"], default="homography")
    g.add_argument("--backend", choices=["bf", "flann"], default="bf", help="SIFT matcher: exact brute force or approximate FLANN (ORB: brute force)")
    g = p.add_argument_group("CNN / ViT embeddings")
    g.add_argument("--image-size", type=int, default=512, help="longer image side fed to the network")
    g.add_argument("--scales", type=float, nargs="+", default=[1.0], help="multi-scale, e.g. 1 0.7071 0.5")
    g.add_argument("--weights", help="checkpoint for resnet-gem, e.g. Radenovic's fine-tuned GeM network")
    g.add_argument("--whiten", action="store_true", help="add the learned-whitening layer (for such checkpoints)")
    g.add_argument("--dinov2-name", default="dinov2_vitb14")
    g.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    return p.parse_args(argv)


def run_name(a) -> str:
    if a.method in ("sift", "orb"):
        name = f"{a.method}_n{a.nfeatures}_r{a.ratio}_t{a.ransac_thresh}_{a.model}_s{a.max_side}"
        name += "_flann" if (a.method == "sift" and a.backend == "flann") else ""
    elif a.method == "hsv":
        name = f"hsv_s{a.max_side}"
    elif a.method == "random":
        name = f"random_seed{a.seed}"
    else:
        name = (a.dinov2_name if a.method == "dinov2" else a.method) + ("_ckpt" if a.weights else "")
        name += f"_{a.image_size}" + (f"_ms{len(a.scales)}" if len(a.scales) > 1 else "")
    return name + (f"_nrefs{a.n_refs}" if a.n_refs else "")


def _key(*parts) -> str:
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:20]


# --------------------------------------------------------------------------- methods
def run_classical(ds, a):
    cache = Path(a.cache) / "features"
    refs, t_index, hits = [], 0.0, 0
    for i in tqdm(range(len(ds.refs)), desc="reference features"):
        f, dt, hit = classical.extract_cached(ds.ref_path(i), a.method, a.nfeatures, a.max_side, None, cache)
        refs.append(f)
        t_index += dt
        hits += int(hit)
    scores = np.zeros((len(ds.queries), len(refs)))
    t_extract = t_search = 0.0
    for qi in tqdm(range(len(ds.queries)), desc="queries"):
        t0 = time.perf_counter()
        q = classical.extract(load_image(ds.query_path(qi), a.max_side, ds.query_bbox(qi)), a.method, a.nfeatures)
        t1 = time.perf_counter()
        scores[qi] = classical.score_query(q, refs, a.method, a.ratio, a.model, a.ransac_thresh, a.backend)
        t2 = time.perf_counter()
        t_extract += t1 - t0
        t_search += t2 - t1
    nq = max(len(ds.queries), 1)
    timing = {"extract_ms": 1e3 * t_extract / nq, "search_ms": 1e3 * t_search / nq}
    return scores, timing, sum(f.nbytes for f in refs), {"index_s": t_index, "index_cache_hits": hits}


def run_embedding(ds, a):
    from .embeddings import Embedder          # lazy: needs torch

    emb = Embedder(a.method, a.image_size, a.device, a.weights, a.dinov2_name, a.scales, a.whiten)
    emb.warmup()
    cache = Path(a.cache) / "embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / (_key(ds.root.resolve(), list(ds.refs["path"]), a.method, a.image_size, a.scales,
                      a.weights, a.whiten, a.dinov2_name) + ".npy")
    if f.exists():
        R, t_index = np.load(f), None
    else:
        t0 = time.perf_counter()
        R = np.stack([emb.embed(load_image(ds.ref_path(i))) for i in tqdm(range(len(ds.refs)), desc="reference embeddings")])
        t_index = time.perf_counter() - t0
        np.save(f, R)
    scores = np.zeros((len(ds.queries), len(R)), dtype=np.float32)
    t_extract = t_search = 0.0
    for qi in tqdm(range(len(ds.queries)), desc="queries"):
        t0 = time.perf_counter()
        v = emb.embed(load_image(ds.query_path(qi), None, ds.query_bbox(qi)))
        t1 = time.perf_counter()
        scores[qi] = R @ v                      # cosine similarity (unit vectors)
        t2 = time.perf_counter()
        t_extract += t1 - t0
        t_search += t2 - t1
    nq = max(len(ds.queries), 1)
    timing = {"extract_ms": 1e3 * t_extract / nq, "search_ms": 1e3 * t_search / nq}
    return scores, timing, R.nbytes, {"index_s": t_index, "index_cache_hits": int(t_index is None) * len(R)}


def run_simple(ds, a):
    nq, nr = len(ds.queries), len(ds.refs)
    if a.method == "random":
        t0 = time.perf_counter()
        scores = baselines.random_scores(nq, nr, a.seed)
        return scores, {"extract_ms": 0.0, "search_ms": 1e3 * (time.perf_counter() - t0) / max(nq, 1)}, 0, {}
    t0 = time.perf_counter()
    hr = np.stack([baselines.hsv_hist(load_image(ds.ref_path(i), a.max_side)) for i in tqdm(range(nr), desc="reference histograms")])
    t_index = time.perf_counter() - t0
    sr = np.sqrt(hr)
    scores = np.zeros((nq, nr))
    t_extract = t_search = 0.0
    for qi in tqdm(range(nq), desc="queries"):
        t0 = time.perf_counter()
        h = baselines.hsv_hist(load_image(ds.query_path(qi), a.max_side, ds.query_bbox(qi)))
        t1 = time.perf_counter()
        scores[qi] = sr @ np.sqrt(h)
        t2 = time.perf_counter()
        t_extract += t1 - t0
        t_search += t2 - t1
    timing = {"extract_ms": 1e3 * t_extract / max(nq, 1), "search_ms": 1e3 * t_search / max(nq, 1)}
    return scores, timing, hr.nbytes, {"index_s": t_index, "index_cache_hits": 0}


# --------------------------------------------------------------------------- reporting
def by_tag(per_query: pd.DataFrame, tag_cols: list) -> pd.DataFrame:
    """Top-1 / recall@5 per value of every condition tag (known queries only)."""
    known = per_query[per_query["known"]]
    rows = []
    for c in tag_cols:
        for value, g in known.groupby(c, dropna=False):
            rows.append({"tag": c, "value": value, "n": len(g),
                         "top1": float((g["rank"] == 1).mean()), "recall@5": float((g["rank"] <= 5).mean())})
    return pd.DataFrame(rows)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def finish(ds, a, name, scores, timing, index_bytes, extra) -> dict:
    ref_labels, true = ds.refs["label"].tolist(), ds.queries["label"].tolist()
    label_scores, labels = metrics.aggregate_by_label(scores, ref_labels)
    summary = metrics.summarize(label_scores, labels, true, ks=(1, 5))

    per_query = ds.queries.copy()
    per_query["pred"] = [labels[i] for i in label_scores.argmax(axis=1)]
    per_query["top_score"] = label_scores.max(axis=1)
    per_query["rank"] = metrics.rank_of_truth(label_scores, labels, true)
    per_query["known"] = ds.known_mask

    out = Path(a.out) / ds.name / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "scores.npy", scores.astype(np.float32))
    per_query.to_csv(out / "per_query.csv", index=False)
    tags = by_tag(per_query, ds.tag_columns)
    if len(tags):
        tags.to_csv(out / "by_tag.csv", index=False)

    result = {"dataset": ds.name, "method": a.method, "run": name, "n_refs": len(ds.refs), **summary, **timing,
              "query_ms": timing["extract_ms"] + timing["search_ms"],
              "index_mb_per_1k_images": index_bytes / max(len(ds.refs), 1) * 1000 / 1e6, **extra, "args": vars(a)}
    with open(out / "metrics.json", "w") as fh:
        json.dump(result, fh, indent=2, default=_json_default)
    return result


def main(argv=None) -> dict:
    a = parse_args(argv)
    ds = load_dataset(a.dataset, a.n_refs, a.max_queries, a.seed)
    missing = ds.missing_files()
    if missing:
        raise SystemExit(f"{len(missing)} images listed in the manifests are missing, e.g. {missing[:3]}")
    name = run_name(a)
    print(f"{name} on {ds.name}: {len(ds.refs)} references, {len(ds.queries)} queries "
          f"({int((~ds.known_mask).sum())} unknown)")
    if a.method in ("sift", "orb"):
        res = run_classical(ds, a)
    elif a.method in ("hsv", "random"):
        res = run_simple(ds, a)
    else:
        res = run_embedding(ds, a)
    m = finish(ds, a, name, *res)
    shown = "  ".join(f"{k}={m[k]:.3f}" for k in ("top1", "recall@5", "mrr", "auroc_known_vs_unknown") if k in m)
    print(f"{shown}  | {m['query_ms']:.1f} ms/query | {m['index_mb_per_1k_images']:.1f} MB per 1k references")
    print(f"results written to {Path(a.out) / ds.name / name}")
    return m


if __name__ == "__main__":
    main()
