"""Tables, charts and galleries for the report, from the files in results/ (no number is typed by hand).

    python scripts/make_figures.py            # writes report/figures/*.png and results/tables/*.csv, *.md

A figure whose runs do not exist yet is skipped with a message.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import classical, metrics  # noqa: E402
from src.data import load_dataset, load_image  # noqa: E402

TEASER = "queries/47880/0674d9a4bf9eb258.jpg"
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e4e4e4", "#a9adb3"
STYLE = {"SIFT + RANSAC": ("#257de0", "o"), "ORB + RANSAC": ("#00b894", "s"), "ResNet-50 GAP": ("#f2a600", "^"),
         "ResNet-50 GeM": ("#f47230", "v"), "GeM fine-tuned": ("#008a17", "P"), "DINOv2": ("#6a4ce2", "D"),
         "Hybrid": ("#ee7fac", "X"), "SIFT matches, no RANSAC": (GREY, "o"), "ORB matches, no RANSAC": (GREY, "s"),
         "HSV histogram": (GREY, "x"), "Random": (GREY, ".")}
DATASETS = {"smvs_books": "Book covers (SMVS)", "gldv2_test": "Landmarks (GLDv2 subset)",
            "own_landmarks": "Own landmark photos", "controlled": "Controlled set"}
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 9.5, "axes.edgecolor": GRID, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
                     "axes.axisbelow": True, "axes.titlesize": 10.5, "axes.titleweight": "semibold",
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "xtick.major.size": 0, "ytick.major.size": 0, "lines.linewidth": 2, "figure.constrained_layout.use": True})


def display(m):
    a = m["args"]
    if m["method"] in ("sift", "orb"):
        return m["method"].upper() + (" matches, no RANSAC" if a["model"] == "none" else " + RANSAC")
    if m["method"] == "resnet-gem" and "finetuned" in (a.get("weights") or ""):
        return "GeM fine-tuned"
    return {"resnet-gap": "ResNet-50 GAP", "resnet-gem": "ResNet-50 GeM", "dinov2": "DINOv2", "hybrid": "Hybrid",
            "hsv": "HSV histogram", "random": "Random"}[m["method"]]


def load_runs(folder: Path):
    runs = []
    for f in sorted(folder.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        m["name"], m["dir"] = display(m), f.parent
        runs.append(m)
    return runs


def wilson(p, n, z=1.96):
    c, d = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - d, c + d


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", facecolor="white")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


# ------------------------------------------------------------------ E1, E5: main comparison
def main_table(res, tables):
    rows = []
    for d, title in DATASETS.items():
        for m in load_runs(res / d):
            lo, hi = wilson(m["top1"], m["n_known"])
            rows.append({"dataset": title, "method": m["name"], "n_known": m["n_known"], "top1": m["top1"], "top1_lo": lo,
                         "top1_hi": hi, "recall@5": m["recall@5"], "mrr": m["mrr"], "auroc": m.get("auroc_known_vs_unknown"),
                         "query_ms": m["query_ms"], "mb_per_1k": m["index_mb_per_1k_images"], "run": m["run"]})
    df = pd.DataFrame(rows)
    order = {n: i for i, n in enumerate(STYLE)}
    df = df.sort_values(["dataset", "method"], key=lambda s: s.map(order) if s.name == "method" else s)
    df.to_csv(tables / "e1_main.csv", index=False)
    return df


def fig_main(df, out):
    shown = [t for k, t in DATASETS.items() if k != "controlled" and (df["dataset"] == t).any()]
    if not shown:
        return print("skipped: main comparison (no runs)")
    fig, axes = plt.subplots(1, len(shown), figsize=(3.4 + 3.1 * len(shown), 3.7), sharey=True, squeeze=False)
    names = [n for n in STYLE if n in set(df["method"])][::-1]
    for ax, title in zip(axes[0], shown):
        d = df[df["dataset"] == title].set_index("method")
        for y, n in enumerate(names):
            if n not in d.index:
                continue
            r = d.loc[n]
            ax.barh(y, 100 * r["top1"], height=0.62, color=STYLE[n][0])
            ax.plot([100 * r["top1_lo"], 100 * r["top1_hi"]], [y, y], color=INK, lw=1.1)
            ax.text(100 * r["top1_hi"] + 1.5, y, f"{100 * r['top1']:.1f}", va="center", color=INK, fontsize=9)
        ax.set(xlim=(0, 108), title=f"{title}, n = {int(d['n_known'].iloc[0])}", xlabel="Top-1 accuracy (%), line = 95% interval")
        ax.set_yticks(range(len(names)), names, color=INK)
        ax.grid(axis="y", visible=False)
    save(fig, out, "e1_main")


def fig_rejection(res, out, tables):
    rows, panels = [], [(k, t) for k, t in DATASETS.items() if any(m["n_unknown"] for m in load_runs(res / k))]
    if not panels:
        return print("skipped: rejection (no unknown queries)")
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels) + 0.6, 3.9), squeeze=False)
    for ax, (k, title) in zip(axes[0], panels):
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls=(0, (6, 4)))
        for m in load_runs(res / k):
            if STYLE[m["name"]][0] == GREY:
                continue
            q = pd.read_csv(m["dir"] / "per_query.csv", dtype={"label": str})
            pos, neg = q.loc[q["known"], "top_score"].to_numpy(), q.loc[~q["known"], "top_score"].to_numpy()
            t = np.r_[np.inf, np.unique(np.r_[pos, neg])[::-1]]
            fpr, tpr = (neg[None] >= t[:, None]).mean(1), (pos[None] >= t[:, None]).mean(1)
            correct = (q["known"] & (q["rank"] == 1)).to_numpy()
            ok5 = np.flatnonzero(fpr <= 0.05).max()
            rows.append({"dataset": title, "method": m["name"], "auroc": metrics.auroc(pos, neg),
                         "accepted_known_at_5pct_false_alarms": tpr[ok5],
                         "correct_and_accepted_at_5pct": float((correct & (q["top_score"] >= t[ok5])).sum() / q["known"].sum()),
                         "threshold_at_5pct": t[ok5]})
            ax.plot(fpr, tpr, color=STYLE[m["name"]][0], label=f"{m['name']} ({rows[-1]['auroc']:.2f})")
        ax.set(xlabel="Unknown queries wrongly accepted", ylabel="Known queries accepted", title=title, xlim=(0, 1), ylim=(0, 1.01))
        ax.legend(title="AUROC", loc="lower right", fontsize=8.5)
    save(fig, out, "e5_rejection")
    pd.DataFrame(rows).to_csv(tables / "e5_rejection.csv", index=False)


# ------------------------------------------------------------------ E2: robustness by condition
def fig_robustness(res, out, tables):
    runs = [m for m in load_runs(res / "controlled") if STYLE[m["name"]][0] != GREY]
    if not runs:
        return print("skipped: robustness (no runs on the controlled set)")
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.2), sharey=True)
    rows, handles = [], {}
    for m in runs:
        q = pd.read_csv(m["dir"] / "per_query.csv", dtype={"label": str})
        q["hit"], q["x"] = q["rank"] == 1, q["level"].str.split("=").str[1].astype(float)
        clean = q.loc[q["condition"] == "none", "hit"].mean()
        conds = [c for c in q["condition"].unique() if c != "none"]
        for ax, c in zip(axes.flat, conds):
            g = q[q["condition"] == c].groupby("x", sort=False)["hit"].mean()       # already mild -> severe
            y = 100 * np.r_[clean, g.to_numpy()]
            col, mk = STYLE[m["name"]]
            handles[m["name"]] = ax.plot(range(len(y)), y, color=col, marker=mk, ms=6.5, mec="white", mew=1)[0]
            ax.set_xticks(range(len(y)), ["none"] + [f"{v:g}" for v in g.index])
            ax.set(title=c.capitalize(), ylim=(-3, 104))
            rows += [{"method": m["name"], "condition": c, "level": v, "top1": h} for v, h in g.items()]
        rows.append({"method": m["name"], "condition": "none", "level": 0, "top1": clean})
    for ax in axes[:, 0]:
        ax.set_ylabel("Top-1 accuracy (%)")
    names = [n for n in STYLE if n in handles]
    fig.legend([handles[n] for n in names], names, loc="outside upper center", ncols=len(names), fontsize=9)
    save(fig, out, "e2_robustness")
    pd.DataFrame(rows).pivot_table(index=["condition", "level"], columns="method", values="top1", sort=False).to_csv(tables / "e2_robustness.csv")


def fig_real_tags(res, out, tables):
    """Per-condition accuracy on real photos, for every tag column of a dataset (by_tag.csv)."""
    for k in ("smvs_books", "own_landmarks"):
        frames = [pd.read_csv(m["dir"] / "by_tag.csv").assign(method=m["name"]) for m in load_runs(res / k)
                  if (m["dir"] / "by_tag.csv").exists() and STYLE[m["name"]][0] != GREY]
        if not frames:
            continue
        d = pd.concat(frames)
        d.to_csv(tables / f"e2_{k}_tags.csv", index=False)
        tags = list(d["tag"].unique())
        fig, axes = plt.subplots(1, len(tags), figsize=(4.8 * len(tags), 3.4), sharey=True, squeeze=False)
        for ax, tag in zip(axes[0], tags):
            t = d[d["tag"] == tag].pivot(index="value", columns="method", values="top1") * 100
            w = 0.8 / len(t.columns)
            for i, n in enumerate([n for n in STYLE if n in t.columns]):
                ax.bar(np.arange(len(t)) + (i - (len(t.columns) - 1) / 2) * w, t[n], w * 0.88, color=STYLE[n][0], label=n)
            ax.set_xticks(range(len(t)), t.index)
            ax.set(title=tag.replace("_", " ").capitalize(), ylim=(0, 104))
            ax.grid(axis="x", visible=False)
        axes[0][0].set_ylabel("Top-1 accuracy (%)")
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside upper center", ncols=4, fontsize=9)
        save(fig, out, f"e2_{k}_tags")


# ------------------------------------------------------------------ E3: parameter sweeps (dev set)
def fig_sweeps(res, dev, out, tables):
    runs = load_runs(res / dev)
    if not runs:
        return print("skipped: sweeps (no dev runs)")
    base = {"ratio": 0.8, "ransac_thresh": 4.0, "nfeatures": 2000, "max_side": 800, "model": "homography", "unique": True, "solver": "usac"}
    titles = {"ratio": "Ratio-test threshold", "ransac_thresh": "RANSAC threshold (px)", "nfeatures": "Keypoints per image",
              "max_side": "Longer image side (px)", "model": "Geometric model", "image_size": "Network input size (px)"}
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.2), sharey=True)
    rows, handles = [], {}
    for ax, p in zip(axes.flat, titles):
        cats = []
        for name, (col, mk) in STYLE.items():
            pts = []
            for m in runs:
                a = m["args"]
                if p == "image_size":
                    if m["name"] == name and m["method"].startswith(("resnet", "dino")):
                        pts.append((a[p], m))
                elif m["method"] in ("sift", "orb") and m["method"].upper() + " + RANSAC" == name and \
                        all(a[k] == v for k, v in base.items() if k != p):
                    pts.append((a[p], m))
            if not pts:
                continue
            pts.sort(key=lambda t: ["none", "homography", "fundamental"].index(t[0]) if p == "model" else t[0])
            cats = [x for x, _ in pts]
            handles[name] = ax.plot(range(len(pts)), [100 * m["top1"] for _, m in pts], color=col, marker=mk, ms=6.5,
                                    mec="white", mew=1, ls="none" if p == "model" else "-")[0]
            rows += [{"parameter": p, "value": x, "method": name, "top1": m["top1"], "mrr": m["mrr"], "query_ms": m["query_ms"]}
                     for x, m in pts]
        ax.set_xticks(range(len(cats)), [f"{c:g}" if not isinstance(c, str) else c for c in cats])
        ax.margins(x=0.25 if p == "model" else 0.12)
        ax.set_title(titles[p])
    for m in runs:                                 # the two switches go to the table, not into a panel
        a = m["args"]
        for p in ("unique", "solver"):
            if m["method"] in ("sift", "orb") and all(a[k] == v for k, v in base.items() if k != p):
                rows.append({"parameter": p, "value": a[p], "method": m["name"], "top1": m["top1"], "mrr": m["mrr"],
                             "query_ms": m["query_ms"]})
    axes[0, 0].set_ylim(0, None)
    for ax in axes[:, 0]:
        ax.set_ylabel("Dev top-1 accuracy (%)")
    names = [n for n in STYLE if n in handles]
    fig.legend([handles[n] for n in names], names, loc="outside upper center", ncols=len(names), fontsize=9)
    save(fig, out, "e3_sweeps")
    pd.DataFrame(rows).to_csv(tables / "e3_sweeps.csv", index=False)


# ------------------------------------------------------------------ E4: scaling
def fig_scaling(res, data, out, tables):
    """Latency from the timing runs; accuracy of every size from the scores of the one full-size run."""
    runs = [m for m in load_runs(res / "gldv2_scale") if STYLE[m["name"]][0] != GREY]
    timing = [m for m in runs if m["args"]["n_refs"]]
    full = {m["name"]: m for m in runs if not m["args"]["n_refs"] and (m["dir"] / "scores.npy").exists()}
    if not timing or not (data / "gldv2_scale" / "references.csv").exists():
        return print("skipped: scaling (no runs, or data/gldv2_scale is not built)")
    everything = load_dataset(data / "gldv2_scale")
    col = {p: i for i, p in enumerate(everything.refs["path"])}
    rows = []
    for m in timing:
        top1 = np.nan
        parts = [full.get(m["name"])]
        if m["name"] == "Hybrid":                  # its shortlist depends on the size, so re-rank per size
            h = m["args"]
            parts = [next((r for r in full.values() if r["method"] == h["embedder"] and r["args"]["weights"] == h["weights"]), None),
                     full.get("SIFT + RANSAC")]
        if all(parts):
            ds = load_dataset(data / "gldv2_scale", n_refs=m["args"]["n_refs"], seed=m["args"]["seed"])
            idx = [col[p] for p in ds.refs["path"]]
            S = np.load(parts[0]["dir"] / "scores.npy").astype(float)[:, idx]
            if len(parts) == 2:
                inl = np.load(parts[1]["dir"] / "scores.npy")[:, idx]
                for q in range(len(S)):
                    top = np.argsort(-S[q])[: h["shortlist"]]
                    ok = top[inl[q, top] >= h["min_inliers"]]
                    S[q, ok] = 1.0 + inl[q, ok]
            ls, labels = metrics.aggregate_by_label(S, ds.refs["label"].tolist())
            top1 = 100 * metrics.summarize(ls, labels, everything.queries["label"].tolist())["top1"]
        rows.append({"method": m["name"], "n_refs": m["n_refs"], "extract_ms": m["extract_ms"], "search_ms": m["search_ms"],
                     "query_ms": m["query_ms"], "index_mb": m["index_mb_per_1k_images"] * m["n_refs"] / 1000, "top1": top1,
                     "n_queries": len(everything.queries)})
    d = pd.DataFrame(rows).sort_values(["method", "n_refs"])
    d.to_csv(tables / "e4_scaling.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.5))
    for ax, c, t in zip(axes, ["query_ms", "index_mb", "top1"], ["Time per query (ms, 1 CPU thread)", "Index size (MB)", f"Top-1 accuracy (%), n = {d['n_queries'].iloc[0]}"]):
        for n in [n for n in STYLE if n in set(d["method"])]:
            g = d[d["method"] == n]
            ax.plot(g["n_refs"], g[c], color=STYLE[n][0], marker=STYLE[n][1], ms=6, mec="white", mew=1, label=n)
        ax.set_xscale("log")
        if c != "top1":
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 100)
        ticks = sorted(d["n_refs"].unique())
        ax.set_xticks(ticks, [f"{v:,}" for v in ticks], fontsize=8.5)
        ax.minorticks_off()
        ax.set(title=t, xlabel="Database images")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=6, fontsize=9)
    save(fig, out, "e4_scaling")


# ------------------------------------------------------------------ E1 on ROxford / RParis
def revisitop_table(res, tables):
    """mAP of every run that src.revisitop has scored (map.json), Easy / Medium / Hard."""
    rows = {}
    for folder, short in (("roxford5k", "roxf"), ("rparis6k", "rpar")):
        for m in load_runs(res / folder):
            f = m["dir"] / "map.json"
            if f.exists() and m["args"]["model"] != "none":
                v = json.loads(f.read_text())
                rows.setdefault(m["name"], {"method": m["name"]}).update({f"{short}_{p}": v[f"mAP_{p}"] for p in "EMH"})
    if not rows:
        return print("skipped: ROxford / RParis (no map.json)")
    order = list(STYLE)
    pd.DataFrame(sorted(rows.values(), key=lambda r: order.index(r["method"]))).to_csv(tables / "revisitop.csv", index=False)
    print("wrote", tables / "revisitop.csv")


# ------------------------------------------------------------------ galleries
def tile(path, w=300, h=225):
    img = load_image(path, 700)
    s = min(w / img.shape[1], h / img.shape[0])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 245, np.uint8)
    y, x = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
    canvas[y: y + img.shape[0], x: x + img.shape[1]] = img
    return canvas[..., ::-1]


def best_embedding(runs):
    c = [m for m in runs if m["method"].startswith(("resnet", "dino"))]
    return max(c, key=lambda m: m["top1"]) if c else None


def pair_of_runs(res, k):
    runs = load_runs(res / k)
    sift = next((m for m in runs if m["name"] == "SIFT + RANSAC"), None)
    return sift, best_embedding(runs), next((m for m in runs if m["name"] == "Hybrid"), None)


def fig_gallery(res, data, k, out, tables, rng):
    """Rows of queries by outcome: both right, only SIFT, only embedding, both wrong (random picks)."""
    sift, emb, _ = pair_of_runs(res, k)
    if not sift or not emb:
        return print(f"skipped: gallery {k}")
    ds = load_dataset(data / k)
    qs, qe = (pd.read_csv(m["dir"] / "per_query.csv") for m in (sift, emb))
    s, e, kn = (qs["rank"] == 1).to_numpy(), (qe["rank"] == 1).to_numpy(), ds.known_mask
    groups = [("Both correct", kn & s & e), ("Only SIFT correct", kn & s & ~e), (f"Only {emb['name']} correct", kn & ~s & e),
              ("Both wrong", kn & ~s & ~e)]
    pd.DataFrame([{"outcome": g, "n": int(m.sum()), "share": float(m.sum() / kn.sum())} for g, m in groups]).to_csv(
        tables / f"complementarity_{k}.csv", index=False)
    S, E = np.load(sift["dir"] / "scores.npy"), np.load(emb["dir"] / "scores.npy")
    labels = ds.refs["label"].to_numpy()
    fig, axes = plt.subplots(4, 6, figsize=(9.6, 6.1))
    for row, (title, mask) in zip(axes, groups):
        idx = np.flatnonzero(mask)
        idx = rng.choice(idx, min(2, len(idx)), replace=False)
        for ax in row:
            ax.axis("off")
        for j, qi in enumerate(idx):
            truth = ds.queries["label"].iloc[qi]
            cells = [("Query", ds.query_path(qi), None)]
            for name, M in (("SIFT", S), (emb["name"], E)):
                r = int(M[qi].argmax())
                score = f"{int(M[qi, r])} inliers" if name == "SIFT" else f"cos {M[qi, r]:.2f}"
                cells.append((f"{name}: {score}", ds.ref_path(r), labels[r] == truth))
            for ax, (cap, path, ok) in zip(row[3 * j: 3 * j + 3], cells):
                ax.imshow(tile(path))
                mark = "" if ok is None else ("✓ " if ok else "✗ ")
                ax.set_title(mark + cap, fontsize=7.6, pad=3, loc="center", fontweight="normal", color=INK)
        row[0].text(-0.06, 0.5, title, transform=row[0].transAxes, rotation=90, ha="right", va="center", fontsize=8.5, fontweight="semibold")
    save(fig, out, f"gallery_{k}")


def fig_teaser(res, data, k, out, rng, query=None):
    """One query that both methods get right: matches, overlay, embedding top 5. `query` (a path from
    queries.csv) picks the example; without it the one with the median SIFT inlier count is used."""
    sift, emb, _ = pair_of_runs(res, k)
    if not sift or not emb:
        return print(f"skipped: teaser {k}")
    ds, a = load_dataset(data / k), sift["args"]
    q = pd.read_csv(sift["dir"] / "per_query.csv")
    e = pd.read_csv(emb["dir"] / "per_query.csv")
    ok = q[(q["rank"] == 1) & (e["rank"] == 1) & (q["top_score"] >= 30)].sort_values("top_score")
    if ok.empty:
        return print(f"skipped: teaser {k} (no confident query)")
    chosen = np.flatnonzero(q["path"] == query) if query else []
    qi = int(chosen[0]) if len(chosen) else int(ok.index[len(ok) // 2])
    ri = int(np.load(sift["dir"] / "scores.npy")[qi].argmax())
    qi_img, r_img = load_image(ds.query_path(qi), a["max_side"], ds.query_bbox(qi)), load_image(ds.ref_path(ri), a["max_side"])
    fq, fr = classical.extract(qi_img, "sift", a["nfeatures"]), classical.extract(r_img, "sift", a["nfeatures"])
    ir, iq = classical.QueryMatcher(fq, "sift", "blas").match(fr, a["ratio"], a["unique"])
    res_ = classical.verify(fr, fq, ir, iq, "homography", a["ransac_thresh"], solver=a["solver"])
    over = classical.draw_overlay(qi_img, fr.shape, res_.H, thickness=5)
    fig = plt.figure(figsize=(9.6, 3.9))
    g = fig.add_gridspec(2, 10, height_ratios=[1.45, 1])
    panels = [(g[0, :3], qi_img, "Query photo"), (g[0, 3:7], classical.draw_matches(r_img, fr, over, fq, res_.ir, res_.iq, 60),
              f"SIFT + RANSAC: {res_.inliers} inlier matches to the best reference")]
    for spec, img, t in panels:
        ax = fig.add_subplot(spec)
        ax.imshow(img[..., ::-1])
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    ax = fig.add_subplot(g[0, 7:])
    ax.imshow(over[..., ::-1])
    ax.set_title("Reference outline found in the query", fontsize=9)
    ax.axis("off")
    E = np.load(emb["dir"] / "scores.npy")[qi]
    truth = ds.queries["label"].iloc[qi]
    for j, r in enumerate(np.argsort(-E)[:5]):
        ax = fig.add_subplot(g[1, 2 * j: 2 * j + 2])
        ax.imshow(tile(ds.ref_path(int(r))))
        good = ds.refs["label"].iloc[int(r)] == truth
        ax.set_title(f"{emb['name']} #{j + 1}: cos {E[r]:.2f} {'✓' if good else '✗'}", fontsize=8.5, loc="center", fontweight="normal")
        ax.axis("off")
    save(fig, out, f"teaser_{k}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--dev", default="gldv2_dev")
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--teaser-query", default=TEASER, help="example shown in the teaser (path in queries.csv)")
    a = ap.parse_args()
    res, data, out = Path(a.results), Path(a.data), Path(a.out)
    tables = res / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    df = main_table(res, tables)
    fig_main(df, out)
    fig_rejection(res, out, tables)
    fig_robustness(res, out, tables)
    fig_real_tags(res, out, tables)
    fig_sweeps(res, a.dev, out, tables)
    fig_scaling(res, data, out, tables)
    revisitop_table(res, tables)
    for k in ("smvs_books", "gldv2_test", "own_landmarks"):
        if (data / k / "queries.csv").exists():
            fig_teaser(res, data, k, out, rng, a.teaser_query if k == "gldv2_test" else None)
            fig_gallery(res, data, k, out, tables, rng)


if __name__ == "__main__":
    main()
