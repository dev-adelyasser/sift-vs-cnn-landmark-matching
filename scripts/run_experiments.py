"""Run the experiments E1-E6 and store everything the figures and the report need.

    python scripts/run_experiments.py e3 --jobs 4          # parameter sweeps, development set only
    python scripts/run_experiments.py select               # best dev value of each parameter -> configs/selected.json
    python scripts/run_experiments.py e1 e2 e4 --jobs 4     # final runs on test data with the selected values

E5 (unknown rejection) and E6 (hybrid) are part of the e1 runs. Finished runs are skipped, so a stopped
batch can be started again; --force repeats them. Every worker uses one CPU thread. `e4` measures latency
of every database size with one process at a time, after one accuracy run at the full size.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import run_eval  # noqa: E402

SELECTED = ROOT / "configs" / "selected.json"
IMAGENET = "weights/resnet50_a1_0.pth"
GEM_FT = "weights/gem_finetuned.pth"
SIFT = {"ratio": [0.7, 0.75, 0.8, 0.85, 0.9], "ransac-thresh": [2.0, 4.0, 8.0, 12.0], "nfeatures": [500, 1000, 2000],
        "max-side": [480, 640, 800], "model": ["homography", "fundamental", "none"]}
DEFAULTS = {"ratio": 0.8, "ransac-thresh": 4.0, "nfeatures": 2000, "max-side": 800, "model": "homography",
            "unique": True}
SIZES = [224, 384, 512, 768]


def flags(cfg):
    out = []
    for k, v in cfg.items():
        out += ([f"--{k}"] if v is True else [] if v is False or v is None else [f"--{k}", str(v)])
    return out


def embedders():
    """(method, extra options) of every network whose weights are on this machine."""
    out = []
    if (ROOT / IMAGENET).exists():
        out += [("resnet-gap", {"weights": IMAGENET}), ("resnet-gem", {"weights": IMAGENET})]
    if (ROOT / GEM_FT).exists():
        out.append(("resnet-gem", {"weights": GEM_FT}))
    if os.environ.get("USE_DINOV2") == "1":
        out.append(("dinov2", {"dinov2-name": "dinov2_vits14"}))
    return out


def key(method, extra):
    return "gem-finetuned" if extra.get("weights") == GEM_FT else method


def sweep_jobs(dev):
    jobs = []
    for method in ("sift", "orb"):
        jobs += [(dev, method, {**DEFAULTS, "unique": u, "count-baseline": u}) for u in (True, False)]
        jobs.append((dev, method, {**DEFAULTS, "solver": "ransac"}))
        for name, values in SIFT.items():
            values = [v for v in values if v != "none"]             # comes with the default run
            jobs += [(dev, method, {**DEFAULTS, name: v}) for v in values if v != DEFAULTS[name]]
    for method, extra in embedders():
        jobs += [(dev, method, {**extra, "image-size": s}) for s in SIZES]
    return jobs


def final_jobs(ds, sel):
    jobs = [(ds, "random", {}), (ds, "hsv", {})]
    for method in ("sift", "orb"):
        jobs.append((ds, method, {**sel[method], "count-baseline": True}))
    for method, extra in embedders():
        jobs.append((ds, method, {**extra, "image-size": sel[key(method, extra)]["image-size"]}))
    if "hybrid" in sel:
        jobs.append((ds, "hybrid", sel["hybrid"]))
    return jobs


def run(job, a, threads=1):
    ds, method, cfg = job
    argv = ["--dataset", ds, "--method", method, "--threads", str(threads), "--out", a.out, *flags(cfg)]
    parsed = run_eval.parse_args(argv)
    done = Path(a.out) / Path(ds).name / run_eval.run_name(parsed) / "metrics.json"
    if done.exists() and not a.force:
        return
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
    p = subprocess.run([sys.executable, "-m", "src.run_eval", *argv], cwd=ROOT, env=env, capture_output=True, text=True)
    tail = [l for l in p.stdout.splitlines() if "ms/query" in l]
    print(f"{Path(ds).name}/{done.parent.name}: " + (tail[-1] if p.returncode == 0 and tail else "FAILED\n" + p.stderr[-1500:]),
          flush=True)


def metrics_of(ds, method, cfg, a):
    parsed = run_eval.parse_args(["--dataset", ds, "--method", method, *flags(cfg)])
    f = Path(a.out) / Path(ds).name / run_eval.run_name(parsed) / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else None


def select(a):
    """Dev set only. Best value of each parameter on its own, then all of them together; the combination is used
    only if it beats the best single change, because the parameters interact (e.g. pixels and image size)."""
    def score(method, cfg):
        m = metrics_of(a.dev, method, cfg, a)
        return (round(m["top1"], 4), round(m["mrr"], 4)) if m else (-1, -1)

    sel = {}
    for method in ("sift", "orb"):
        best = {}
        for name, values in {**SIFT, "unique": [True, False]}.items():
            if name == "model":
                values = ["homography", "fundamental"]           # "none" is a baseline, not a candidate
            default = DEFAULTS[name]
            ordered = [default] + [v for v in values if v != default]
            best[name] = max(ordered, key=lambda v: score(method, {**DEFAULTS, name: v}))
        singles = [{**DEFAULTS, n: v} for n, v in best.items()] + [dict(DEFAULTS)]
        single = max(singles, key=lambda c: score(method, c))
        run((a.dev, method, best), a)
        sel[method] = best if score(method, best) > score(method, single) else single
    for method, extra in embedders():
        s = max([512] + [v for v in SIZES if v != 512], key=lambda v: score(method, {**extra, "image-size": v}))
        sel[key(method, extra)] = {"image-size": s}
    # the hybrid uses the best embedding on dev; its shortlist and inlier threshold are chosen by `hybrid`
    SELECTED.parent.mkdir(exist_ok=True)
    old = json.loads(SELECTED.read_text()) if SELECTED.exists() else {}
    if "hybrid" in old:
        sel["hybrid"] = old["hybrid"]
    SELECTED.write_text(json.dumps(sel, indent=2))
    print(json.dumps(sel, indent=2))


def hybrid_sweep(a):
    """Shortlist size and inlier threshold of the hybrid, on the dev set."""
    sel = json.loads(SELECTED.read_text())
    best = max(embedders(), key=lambda e: metrics_of(a.dev, e[0], {**e[1], **sel[key(*e)]}, a)["top1"])
    base = {**sel["sift"], "embedder": best[0], **{k: v for k, v in best[1].items()}, **sel[key(*best)]}
    grid = [{**base, "shortlist": k, "min-inliers": m} for k in (10, 20, 50) for m in (8, 12, 15, 20, 30)]
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda c: run((a.dev, "hybrid", c), a), grid))
    ms = [metrics_of(a.dev, "hybrid", c, a) for c in grid]
    i = max(range(len(grid)), key=lambda i: (round(ms[i]["top1"], 4), round(ms[i]["mrr"], 4), -grid[i]["shortlist"]))
    sel["hybrid"] = grid[i]
    SELECTED.write_text(json.dumps(sel, indent=2))
    print("selected", grid[i], "dev top-1", ms[i]["top1"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="+", choices=["e3", "select", "hybrid", "e1", "e2", "e4"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results")
    ap.add_argument("--dev", default="data/gldv2_dev")
    ap.add_argument("--test", nargs="+", default=["data/gldv2_test"], help="datasets of the main comparison")
    ap.add_argument("--controlled", default="data/controlled")
    ap.add_argument("--scale", default="data/gldv2_scale")
    ap.add_argument("--db-sizes", type=int, nargs="+", default=[150, 500, 1500, 5000])
    ap.add_argument("--time-queries", type=int, default=5, help="queries per latency measurement (e4)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    for stage in a.stage:
        if stage == "select":
            select(a)
        elif stage == "hybrid":
            hybrid_sweep(a)
        elif stage == "e3":
            with ThreadPoolExecutor(a.jobs) as ex:
                list(ex.map(lambda j: run(j, a), sweep_jobs(a.dev)))
        else:
            sel = json.loads(SELECTED.read_text())
            jobs = [j for d in ([a.controlled] if stage == "e2" else [a.scale] if stage == "e4" else a.test) for j in final_jobs(d, sel)]
            if stage == "e4":
                jobs = [j for j in jobs if j[1] not in ("random", "hsv")]
                accuracy = [(d, m, {**c, "count-baseline": False}) for d, m, c in jobs
                            if m not in ("orb", "hybrid")]     # the hybrid follows from the SIFT and embedding scores
                timing = [(d, m, {**c, "count-baseline": False, "n-refs": n, "max-queries": a.time_queries})
                          for n in a.db_sizes for d, m, c in jobs]
                pool(accuracy, a)                 # one run at the full size; smaller databases are subsets of it
                for j in timing:                  # latency: nothing else may run at the same time
                    run(j, a)
            else:
                pool(jobs, a)


def pool(jobs, a):
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda j: run(j, a), jobs))


if __name__ == "__main__":
    main()
