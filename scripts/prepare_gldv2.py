"""Build small Google Landmarks v2 subsets (test, dev, scaling) from a few shards of the cleaned train set.

    python scripts/prepare_gldv2.py --work data/gldv2_raw --out data --shards 16

Downloads the metadata and the first N of the 500 public train archives (~1 GB each, CC BY images), keeps
the images listed in train_clean.csv and writes three datasets in the layout of data/README.md:

    gldv2_test/     50 landmarks, 3 references and up to 7 queries each, + unknown-landmark queries
    gldv2_dev/      20 OTHER landmarks, same layout: the only place where parameters are tuned
    gldv2_scale/    gldv2_test references + distractors up to 5,000 images, 50 of the test queries

Everything is drawn with a fixed seed and no image is inspected or removed. Whole landmarks are disjoint
between dev, test, unknown queries and distractors. attribution.csv lists author and license per image.

Caveat: train_clean.csv was made by Yokoo et al. (2020) by keeping images that match others of the same
landmark under local-feature geometric verification. That favours images a SIFT-like method can match.
"""
import argparse
import subprocess
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

URL = "https://s3.amazonaws.com/google-landmark"
KINDS = ["church building", "castle", "château", "monastery", "square", "palace", "cathedral", "abbey", "bridge",
         "suspension bridge", "Buddhist temple", "fort", "Catholic cathedral", "Lutheran cathedral", "city gate",
         "city hall", "theatre", "lighthouse", "skyscraper", "chapel", "parish church", "castle ruin", "house",
         "archaeological site", "rock castle", "tower", "monument", "mosque"]


def stem(p):
    return Path(p).stem


def fetch(url, dest: Path):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(tmp), url], check=True)
        tmp.rename(dest)
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="data/gldv2_raw")
    ap.add_argument("--out", default="data")
    ap.add_argument("--shards", type=int, default=16)
    ap.add_argument("--test-landmarks", type=int, default=50)
    ap.add_argument("--dev-landmarks", type=int, default=20)
    ap.add_argument("--db-size", type=int, default=5000)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    work, out, rng = Path(a.work), Path(a.out), np.random.default_rng(a.seed)

    lab = pd.read_csv(fetch(f"{URL}/metadata/train_clean.csv", work / "train_clean.csv"))
    lab = lab.assign(id=lab["images"].str.split()).explode("id")[["id", "landmark_id"]]
    hier = pd.read_csv(fetch(f"{URL}/metadata/train_label_to_hierarchical.csv", work / "train_label_to_hierarchical.csv"))
    attribution = fetch(f"{URL}/metadata/train_attribution.csv", work / "train_attribution.csv")
    tars = [fetch(f"{URL}/train/images_{k:03d}.tar", work / f"{k:03d}.tar") for k in range(a.shards)]
    members = {}
    for t in tars:
        with tarfile.open(t) as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".jpg"):
                    members[Path(m.name).stem] = t
    lab = lab[lab["id"].isin(members)].sort_values("id")
    print(f"{len(lab)} labelled images in {len(tars)} shards")

    good = set(hier.loc[hier["supercategory"].isin(KINDS), "landmark_id"])
    n = lab["landmark_id"].value_counts()
    cand = np.array(sorted(l for l in n[n >= 10].index if l in good))
    rng.shuffle(cand)
    need = a.test_landmarks + a.dev_landmarks
    if len(cand) < need:
        sys.exit(f"only {len(cand)} landmarks with >= 10 images; use more --shards")
    parts = {"gldv2_test": cand[: a.test_landmarks], "gldv2_dev": cand[a.test_landmarks: need]}
    others = lab[~lab["landmark_id"].isin(cand)].sample(frac=1.0, random_state=a.seed)
    others = others.drop_duplicates("landmark_id")             # one image per landmark: unknowns stay unknown

    plan, frames, used = {}, {}, 0                               # image id -> list of destination files
    for name, n_unknown in (("gldv2_test", 150), ("gldv2_dev", 50)):
        refs, queries = [], []
        for l in parts[name]:
            ids = lab.loc[lab["landmark_id"] == l, "id"].to_numpy().copy()
            rng.shuffle(ids)
            for k, i in enumerate(ids[:10]):
                kind = "references" if k < 3 else "queries"
                rel = f"{kind}/{l}/{i}.jpg"
                plan.setdefault(i, []).append(out / name / rel)
                (refs if k < 3 else queries).append({"path": rel, "label": str(l)})
        for i in others["id"].iloc[used: used + n_unknown]:
            rel = f"queries/__unknown__/{i}.jpg"
            plan.setdefault(i, []).append(out / name / rel)
            queries.append({"path": rel, "label": "__unknown__"})
        used += n_unknown
        frames[name] = (pd.DataFrame(refs), pd.DataFrame(queries))

    refs, queries = frames["gldv2_test"]
    extra = others.iloc[used: used + a.db_size - len(refs)]
    srefs = refs.assign(path="../gldv2_test/" + refs["path"])
    drefs = pd.DataFrame({"path": "distractors/" + extra["id"] + ".jpg", "label": "distractor::" + extra["id"]})
    for i, p in zip(extra["id"], drefs["path"]):
        plan.setdefault(i, []).append(out / "gldv2_scale" / p)
    sq = queries[queries["label"] != "__unknown__"].groupby("label").sample(n=1, random_state=a.seed)
    frames["gldv2_scale"] = (pd.concat([srefs, drefs]), sq.assign(path="../gldv2_test/" + sq["path"]))

    by_tar = {}
    for i in plan:
        by_tar.setdefault(members[i], set()).add(i)
    for t, ids in by_tar.items():
        with tarfile.open(t) as tf:
            for m in tf:
                i = Path(m.name).stem
                if not m.isfile() or i not in ids:
                    continue
                img = cv2.imdecode(np.frombuffer(tf.extractfile(m).read(), np.uint8), cv2.IMREAD_COLOR)
                s = a.max_side / max(img.shape[:2])
                if s < 1:
                    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                for dest in plan[i]:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    att = pd.concat(c[c["id"].isin(plan)] for c in pd.read_csv(attribution, chunksize=200_000))
    names = hier.set_index("landmark_id")["category"].str.rsplit(":", n=1).str[-1]
    for name, (r, q) in frames.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        r.to_csv(out / name / "references.csv", index=False)
        q.to_csv(out / name / "queries.csv", index=False)
        att[att["id"].isin(set(r["path"].map(stem)) | set(q["path"].map(stem)))].to_csv(out / name / "attribution.csv", index=False)
        print(f"{name}: {len(r)} references, {len(q)} queries")
    for name, ls in parts.items():
        pd.DataFrame({"label": ls, "name": [names.get(l, "") for l in ls]}).to_csv(out / name / "landmarks.csv", index=False)


if __name__ == "__main__":
    main()
