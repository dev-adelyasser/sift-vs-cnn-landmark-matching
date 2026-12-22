"""Tests of the parts added on top of the starter code (no datasets needed; torch tests skip without torch).

    python tests/test_extensions.py        (or: pytest tests/)
"""
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from src import classical, revisitop, run_eval, webapp  # noqa: E402
from test_synthetic import make_cover, make_query  # noqa: E402

try:
    import torch

    from src import embeddings
except ImportError:
    torch = None


def toy_dataset(root, n=5):
    for i in range(n):
        for kind in ("references", "queries"):
            (root / kind / f"cover{i}").mkdir(parents=True)
        cv2.imwrite(str(root / "references" / f"cover{i}" / "ref.jpg"), make_cover(i))
        cv2.imwrite(str(root / "queries" / f"cover{i}" / "q.jpg"), make_query(make_cover(i), i)[0])
    manifest(root)
    return root


def manifest(root):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_manifest.py"), "--root", str(root)], check=True,
                   stdout=subprocess.DEVNULL)


def test_blas_matcher_equals_opencv():
    for kind in ("sift", "orb"):
        q = classical.extract(make_query(make_cover(0), 0)[0], kind)
        for i, unique in [(0, False), (0, True), (1, False), (2, True)]:
            r = classical.extract(make_cover(i), kind)
            a, b = (classical.QueryMatcher(q, kind, k).match(r, 0.8, unique) for k in ("bf", "blas"))
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_unique_matches_and_no_ransac_baseline():
    q, r = classical.extract(make_query(make_cover(0), 0)[0]), classical.extract(make_cover(0))
    ir, iq = classical.QueryMatcher(q).match(r, 0.9, unique=True)
    assert len(set(iq.tolist())) == len(iq) > 0
    assert classical.verify(r, q, ir, iq, "none").inliers == len(ir)


def test_usac_agrees_with_classic_ransac():
    q, r = classical.extract(make_query(make_cover(0), 0)[0]), classical.extract(make_cover(0))
    ir, iq = classical.QueryMatcher(q).match(r)
    n = [classical.verify(r, q, ir, iq, solver=s).inliers for s in ("ransac", "usac")]
    assert abs(n[0] - n[1]) <= 0.05 * n[0], n


def test_revisitop_protocols():
    gnd = [{"easy": [0], "hard": [2], "junk": [1]}]
    m = revisitop.evaluate(np.array([[0.8, 0.9, 0.7, 0.1]]), gnd)            # junk first, then both positives
    assert m["mAP_E"] == m["mAP_M"] == m["mAP_H"] == 1.0
    m = revisitop.evaluate(np.array([[0.1, 0.9, 0.7, 0.8]]), gnd)            # medium: neg, hard, easy
    assert abs(m["mAP_M"] - ((0 + 1 / 2) / 4 + (1 / 2 + 2 / 3) / 4)) < 1e-9


def test_rebuilding_the_manifest_keeps_tags():
    with tempfile.TemporaryDirectory() as tmp:
        root = toy_dataset(Path(tmp) / "toy", 2)
        q = pd.read_csv(root / "queries.csv").assign(lighting=["day", "night"])
        q.to_csv(root / "queries.csv", index=False)
        manifest(root)
        assert pd.read_csv(root / "queries.csv")["lighting"].tolist() == ["day", "night"]


def test_web_demo_answers_a_photo():
    with tempfile.TemporaryDirectory() as tmp:
        root = toy_dataset(Path(tmp) / "toy", 3)
        app = webapp.create_app(webapp.Recognizer(webapp.parse_args(["--dataset", str(root), "--cache", tmp + "/c"])))
        client = app.test_client()
        assert client.get("/").status_code == 200 and client.get("/ref/0").status_code == 200
        photo = (root / "queries" / "cover1" / "q.jpg").read_bytes()
        d = client.post("/recognize", data={"photo": (io.BytesIO(photo), "q.jpg")}).get_json()
        assert d["methods"][0]["answer"] == "cover1", d["methods"]
        assert client.post("/recognize", data={"photo": (io.BytesIO(b"no image"), "x")}).status_code == 400


def test_checkpoint_loading_is_strict():
    if torch is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        src = embeddings.ResNetNet(pretrained=False)
        good, bad = Path(tmp) / "good.pth", Path(tmp) / "bad.pth"
        torch.save({"state_dict": src.state_dict()}, good)
        torch.save({"something.else": torch.zeros(1)}, bad)
        dst = embeddings.ResNetNet(pretrained=False)
        embeddings.load_checkpoint(dst, str(good))
        assert torch.equal(src.features[0].weight, dst.features[0].weight)
        src.whiten = torch.nn.Linear(2048, 2048)                  # layer of the fine-tuned "-w" checkpoints
        torch.save({"state_dict": src.state_dict()}, good)
        embeddings.load_checkpoint(dst, str(good))
        assert torch.equal(src.whiten.weight, dst.whiten.weight)
        try:
            embeddings.load_checkpoint(dst, str(bad))
        except ValueError:
            pass
        else:
            raise AssertionError("a wrong checkpoint was accepted")


def test_embedding_and_hybrid_end_to_end():
    if torch is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = toy_dataset(Path(tmp) / "toy", 5)
        ckpt = str(Path(tmp) / "random.pth")
        torch.save(embeddings.ResNetNet(pretrained=False).state_dict(), ckpt)       # untrained: plumbing only
        common = ["--dataset", str(root), "--out", tmp + "/r", "--cache", tmp + "/c", "--weights", ckpt, "--image-size", "96"]
        m = run_eval.main(common + ["--method", "resnet-gem"])
        assert 0 <= m["top1"] <= 1
        h = run_eval.main(common + ["--method", "hybrid", "--embedder", "resnet-gem", "--shortlist", "5"])
        assert h["top1"] == 1.0, h                             # SIFT re-ranking of the whole database fixes the order


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
