"""ROxford5k / RParis6k: run every method with the parameters selected on the GLDv2 development set, then score
it with the official protocols.

    USE_DINOV2=1 python scripts/run_revisitop.py --jobs 4

ORB is left out: with our matcher it is slower than SIFT (see report) and would add several hours.
Nothing is tuned on these benchmarks.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as rx  # noqa: E402
from src import revisitop, run_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="+", default=["data/roxford5k", "data/rparis6k"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    import os
    os.chdir(rx.ROOT)
    sel = json.loads(rx.SELECTED.read_text())
    jobs = [j for d in a.datasets for j in rx.final_jobs(d, sel) if j[1] != "orb"]
    jobs = [(d, m, {**c, "count-baseline": False}) for d, m, c in jobs]
    hybrid = [j for j in jobs if j[1] == "hybrid"]
    sift = [j for j in jobs if j[1] == "sift"]           # keeps all SIFT features in memory: one at a time
    with ThreadPoolExecutor(1) as ex:
        classical = ex.submit(lambda: [rx.run(j, a) for j in sift])
        rx.pool([j for j in jobs if j[1] not in ("sift", "hybrid")], a)
        classical.result()
    for j in hybrid:                                     # afterwards: it reuses the cached features
        rx.run(j, a)
    for d, m, c in jobs:
        run = Path(a.out) / Path(d).name / run_eval.run_name(run_eval.parse_args(["--dataset", d, "--method", m, *rx.flags(c)]))
        score = revisitop.main(["--gnd", str(next(Path(d).glob("gnd_*.pkl"))), "--scores", str(run / "scores.npy")])
        print(Path(d).name, run.name, {k: round(100 * v, 1) for k, v in score.items() if k.startswith("mAP")})


if __name__ == "__main__":
    main()
