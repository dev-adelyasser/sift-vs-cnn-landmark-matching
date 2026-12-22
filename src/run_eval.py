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
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import baselines, classical, metrics
from .data import downscale, load_dataset, load_image

try:
    from tqdm import tqdm
except ImportError:                      # tqdm is optional
    def tqdm(x, **kwargs):
        return x

EMBEDDERS = ["resnet-gap", "resnet-gem", "dinov2"]
METHODS = ["sift", "orb", *EMBEDDERS, "hybrid", "hsv", "random"]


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
    g.add_argument("--model", choices=["homography", "fundamental", "none"], default="homography",
                   help="geometric check; none = count ratio-test matches (baseline)")
    g.add_argument("--solver", choices=["ransac", "usac"], default="usac", help="classic RANSAC loop or OpenCV's USAC")
    g.add_argument("--unique", action="store_true", help="one match per query keypoint (blocks degenerate homographies)")
    g.add_argument("--count-baseline", action="store_true",
                   help="also write the --model none result, from the same matches (its search time includes RANSAC)")
    g.add_argument("--threads", type=int, default=0, help="CPU threads of OpenCV and torch (0 = library default)")
    g.add_argument("--backend", choices=["bf", "blas", "flann"], default="blas",
                   help="SIFT matcher: exact (bf: OpenCV, blas: matrix product) or approximate FLANN (SIFT only)")
    g = p.add_argument_group("CNN / ViT embeddings")
    g.add_argument("--image-size", type=int, default=512, help="longer image side fed to the network")
    g.add_argument("--scales", type=float, nargs="+", default=[1.0], help="multi-scale, e.g. 1 0.7071 0.5")
    g.add_argument("--weights", help="checkpoint for resnet-gem, e.g. Radenovic's fine-tuned GeM network")
    g.add_argument("--whiten", action="store_true", help="add the learned-whitening layer (for such checkpoints)")
    g.add_argument("--dinov2-name", default="dinov2_vitb14")
    g.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    g = p.add_argument_group("hybrid (E6): embedding shortlist, then SIFT + RANSAC re-ranking")
    g.add_argument("--shortlist", type=int, default=20, help="reference images re-ranked per query")
    g.add_argument("--embedder", choices=EMBEDDERS, default="dinov2")
    g.add_argument("--min-inliers", type=int, default=15, help="below this the embedding order is kept")
    return p.parse_args(argv)


def run_name(a) -> str:
    if a.method in ("sift", "orb"):
        name = f"{a.method}_n{a.nfeatures}_r{a.ratio}_t{a.ransac_thresh}_{a.model}_s{a.max_side}"
        name += "_flann" if (a.method == "sift" and a.backend == "flann") else ""
        name += ("_uniq" if a.unique else "") + ("_classic" if a.solver == "ransac" and a.model != "none" else "")
    elif a.method == "hsv":
        name = f"hsv_s{a.max_side}"
    elif a.method == "random":
        name = f"random_seed{a.seed}"
    elif a.method == "hybrid":
        name = f"hybrid_{_embedding_name(a, a.embedder)}_k{a.shortlist}_min{a.min_inliers}"
        name += f"_n{a.nfeatures}_r{a.ratio}_t{a.ransac_thresh}_{a.model}_s{a.max_side}" + ("_uniq" if a.unique else "")
    else:
        name = _embedding_name(a, a.method)
    name += f"_nrefs{a.n_refs}" if a.n_refs else ""
    return name + (f"_maxq{a.max_queries}" if a.max_queries else "")


def _embedding_name(a, method) -> str:
    name = a.dinov2_name if method == "dinov2" else method
    if a.weights and method != "dinov2":
        name += "_" + Path(a.weights).stem
    name += f"_{a.image_size}" + ("_ms" + "-".join(f"{s:g}" for s in a.scales) if list(a.scales) != [1.0] else "")
    return name + ("_lw" if a.whiten else "")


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
        scores[qi] = classical.score_query(q, refs, a.method, a.ratio, a.model, a.ransac_thresh, a.backend, a.unique, a.solver)
        t2 = time.perf_counter()
        t_extract += t1 - t0
        t_search += t2 - t1
    nq = max(len(ds.queries), 1)
    timing = {"extract_ms": 1e3 * t_extract / nq, "search_ms": 1e3 * t_search / nq}
    return scores, timing, sum(f.nbytes for f in refs), {"index_s": t_index, "index_cache_hits": hits}


def load_embedder(a, method):
    from .embeddings import Embedder          # lazy: needs torch

    emb = Embedder(method, a.image_size, a.device, None if method == "dinov2" else a.weights, a.dinov2_name,
                   a.scales, a.whiten)
    emb.warmup()
    return emb


def reference_embeddings(ds, a, emb, method):
    """(n_refs, dim) matrix, cached on disk per image. Returns (matrix, seconds spent, cache hits)."""
    cache = Path(a.cache) / "embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    rows, seconds, hits = [], 0.0, 0
    for i in tqdm(range(len(ds.refs)), desc="reference embeddings"):
        p = ds.ref_path(i).resolve()
        f = cache / (_key(p, os.path.getmtime(p), method, a.image_size, a.scales, a.weights, a.whiten, a.dinov2_name) + ".npy")
        if f.exists():
            rows.append(np.load(f))
            hits += 1
            continue
        t0 = time.perf_counter()
        rows.append(emb.embed(load_image(p)))
        seconds += time.perf_counter() - t0
        tmp = f.with_name(f"{os.getpid()}_{f.name}")
        np.save(tmp, rows[-1])
        os.replace(tmp, f)
    return np.stack(rows), seconds, hits


def run_embedding(ds, a):
    emb = load_embedder(a, a.method)
    R, t_index, hits = reference_embeddings(ds, a, emb, a.method)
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
    return scores, timing, R.nbytes, {"index_s": t_index, "index_cache_hits": hits}


def run_hybrid(ds, a):
    """Cosine ranking; the top `shortlist` references are then matched with SIFT + RANSAC.

    A shortlisted reference with at least `min_inliers` inliers scores 1 + inliers, everything else keeps
    its cosine similarity (<= 1), so verified references come first and the embedding decides the rest.
    """
    emb = load_embedder(a, a.embedder)
    R, t_index, hits = reference_embeddings(ds, a, emb, a.embedder)
    cache = Path(a.cache) / "features"
    refs = [classical.extract_cached(ds.ref_path(i), "sift", a.nfeatures, a.max_side, None, cache)[0]
            for i in tqdm(range(len(ds.refs)), desc="reference features")]
    scores = np.zeros((len(ds.queries), len(R)))
    t_extract = t_search = 0.0
    for qi in tqdm(range(len(ds.queries)), desc="queries"):
        t0 = time.perf_counter()
        img = load_image(ds.query_path(qi), None, ds.query_bbox(qi))
        v = emb.embed(img)
        q = classical.extract(downscale(img, a.max_side), "sift", a.nfeatures)
        t1 = time.perf_counter()
        scores[qi] = R @ v
        top = np.argsort(-scores[qi])[: a.shortlist]
        inl = classical.score_query(q, [refs[i] for i in top], "sift", a.ratio, a.model, a.ransac_thresh,
                                    a.backend, a.unique, a.solver)
        ok = inl >= a.min_inliers
        scores[qi, top[ok]] = 1.0 + inl[ok]
        t2 = time.perf_counter()
        t_extract += t1 - t0
        t_search += t2 - t1
    nq = max(len(ds.queries), 1)
    timing = {"extract_ms": 1e3 * t_extract / nq, "search_ms": 1e3 * t_search / nq}
    return scores, timing, R.nbytes + sum(f.nbytes for f in refs), {"index_s": t_index, "index_cache_hits": hits}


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
    if a.threads:
        cv2.setNumThreads(a.threads)
        if a.method in EMBEDDERS + ["hybrid"]:
            import torch
            torch.set_num_threads(a.threads)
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
    elif a.method == "hybrid":
        res = run_hybrid(ds, a)
    else:
        res = run_embedding(ds, a)
    m = finish(ds, a, name, *res)
    if a.count_baseline and a.method in ("sift", "orb") and a.model != "none":
        b = argparse.Namespace(**{**vars(a), "model": "none"})
        matches = np.round((res[0] - np.floor(res[0])) * 1e6)      # score_query stores them in the decimals
        finish(ds, b, run_name(b), matches, *res[1:])
    shown = "  ".join(f"{k}={m[k]:.3f}" for k in ("top1", "recall@5", "mrr", "auroc_known_vs_unknown") if k in m)
    print(f"{shown}  | {m['query_ms']:.1f} ms/query | {m['index_mb_per_1k_images']:.1f} MB per 1k references")
    print(f"results written to {Path(a.out) / ds.name / name}")
    return m


if __name__ == "__main__":
    main()
