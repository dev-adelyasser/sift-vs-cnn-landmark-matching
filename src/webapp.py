"""Live demo in the browser: upload a photo or use the webcam, see both pipelines answer side by side.

    python -m src.webapp --dataset data/own_landmarks                       # SIFT only
    python -m src.webapp --dataset data/own_landmarks --embedder dinov2     # SIFT + embedding + hybrid

Then open http://127.0.0.1:5000 (the webcam needs localhost or https).
"""
from __future__ import annotations

import argparse
import base64
import time
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from . import classical
from .data import downscale, load_dataset, load_image

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>SIFT vs. CNN demo</title><style>
body{font:16px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:20px;color:#1c2430;background:#fff}
h1{font-size:24px;margin:0 0 4px}p{margin:4px 0 14px;color:#55606e}.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
button,label.b{border:1px solid #2a78d6;background:#2a78d6;color:#fff;border-radius:6px;padding:9px 16px;font:inherit;cursor:pointer}
button.s{background:#fff;color:#2a78d6}input[type=file]{display:none}video{width:320px;border-radius:6px;display:none}
.col{flex:1 1 300px;border-top:3px solid #ccd3dc;padding-top:8px}.col h2{font-size:17px;margin:0}
.ans{font-size:20px;font-weight:600;margin:4px 0}.hit{display:flex;gap:10px;align-items:center;margin:6px 0;font-size:14px}
.hit img{width:72px;height:54px;object-fit:cover;border-radius:4px}img.big{max-width:100%;border-radius:6px;margin-top:8px}
</style><h1>Which landmark or book cover is this?</h1><p id=info></p>
<div class=row><label class=b>Choose a photo<input type=file id=f accept="image/*"></label>
<button class=s id=cam>Use the webcam</button><button id=snap style="display:none">Take the photo</button><span id=st role=status></span></div>
<video id=v autoplay playsinline muted></video><div class=row id=out style="align-items:flex-start;margin-top:18px"></div><div id=vis></div>
<script>
const $=i=>document.getElementById(i),el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e};
fetch('/info').then(r=>r.json()).then(d=>$('info').textContent=`${d.images} reference images of ${d.labels} items in the database`);
async function send(blob){$('st').textContent='Matching...';const fd=new FormData();fd.append('photo',blob);
 const r=await fetch('/recognize',{method:'POST',body:fd});const d=await r.json();
 if(!r.ok){$('st').textContent=d.error;return}$('st').textContent='';$('out').replaceChildren();$('vis').replaceChildren();
 for(const m of d.methods){const c=el('div','col');c.append(el('h2','',m.name),el('div','ans',m.answer),el('div','',`${m.ms.toFixed(0)} ms`));
  for(const h of m.top){const w=el('div','hit'),i=el('img');i.src='/ref/'+h.index;i.alt='';w.append(i,el('span','',`${h.label} (${h.score})`));c.append(w)}$('out').append(c)}
 for(const s of d.images){const i=el('img','big');i.src=s;i.alt='Keypoint matches';$('vis').append(i)}}
$('f').onchange=e=>e.target.files[0]&&send(e.target.files[0]);
$('cam').onclick=async()=>{try{$('v').srcObject=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:1280}});
 $('v').style.display='block';$('snap').style.display='inline'}catch(e){$('st').textContent='The webcam is not available: '+e.message}};
$('snap').onclick=()=>{const c=el('canvas');c.width=$('v').videoWidth;c.height=$('v').videoHeight;c.getContext('2d').drawImage($('v'),0,0);c.toBlob(send,'image/jpeg',.92)};
</script>"""


class Recognizer:
    """All reference features in memory; answers one photo with every loaded method."""

    def __init__(self, a):
        self.a, self.ds = a, load_dataset(a.dataset)
        cache = Path(a.cache)
        self.labels = self.ds.refs["label"].tolist()
        self.names = {}                                     # optional landmarks.csv: label,name
        if (Path(a.dataset) / "landmarks.csv").exists():
            t = pd.read_csv(Path(a.dataset) / "landmarks.csv", dtype=str).dropna()
            self.names = {l: unquote(n).replace("_", " ") for l, n in zip(t["label"], t["name"])}
        self.refs = [classical.extract_cached(self.ds.ref_path(i), "sift", a.nfeatures, a.max_side, None,
                                              cache / "features")[0] for i in range(len(self.ds.refs))]
        self.emb = None
        if a.embedder:
            from .embeddings import Embedder

            self.emb = Embedder(a.embedder, a.image_size, None, a.weights, a.dinov2_name)
            self.R = np.stack([self.emb.embed(load_image(self.ds.ref_path(i))) for i in range(len(self.ds.refs))])

    def top(self, scores, k=5):
        """Best k labels with their best image: [(image index, label, score)]."""
        seen, out = set(), []
        for i in np.argsort(-scores):
            if self.labels[i] not in seen:
                seen.add(self.labels[i])
                out.append((int(i), self.labels[i], float(scores[i])))
            if len(out) == k:
                break
        return out

    def _sift(self, q, idx):
        a = self.a
        return classical.score_query(q, [self.refs[i] for i in idx], "sift", a.ratio, a.model, a.ransac_thresh,
                                     backend="blas", unique=a.unique, solver="usac")

    def __call__(self, img):
        a, methods = self.a, []

        def add(name, t0, scores, threshold, fmt):
            ms, top = 1e3 * (time.perf_counter() - t0), self.top(scores)
            answer = self.names.get(top[0][1], top[0][1]) if top[0][2] >= threshold else "unknown"
            methods.append({"name": name, "ms": ms, "answer": answer,
                            "top": [{"index": i, "label": self.names.get(l, l), "score": fmt(s)} for i, l, s in top]})
            return top[0][0]

        small = downscale(img, a.max_side)
        t0 = time.perf_counter()
        q = classical.extract(small, "sift", a.nfeatures)
        best = add("SIFT + RANSAC", t0, self._sift(q, range(len(self.refs))), a.min_inliers, lambda s: f"{int(s)} inliers")
        if self.emb is not None:
            t0 = time.perf_counter()
            cos = self.R @ self.emb.embed(img)
            add(a.embedder, t0, cos, a.min_cosine, lambda s: f"cosine {s:.2f}")
            t0 = time.perf_counter()
            hyb, order = self.R @ self.emb.embed(img), np.argsort(-cos)[: a.shortlist]
            inl = self._sift(classical.extract(small, "sift", a.nfeatures), order)
            ok = inl >= a.min_inliers
            hyb[order[ok]] = 1 + inl[ok]
            best = add("Hybrid", t0, hyb, a.min_cosine, lambda s: f"{int(s) - 1} inliers" if s > 1.5 else f"cosine {s:.2f}")

        r = self.refs[best]
        ir, iq = classical.QueryMatcher(q).match(r, a.ratio, a.unique)
        res = classical.verify(r, q, ir, iq, a.model, a.ransac_thresh, solver="usac")
        shown = small
        if res.H is not None and res.inliers >= a.min_inliers:
            shown = classical.draw_overlay(small, r.shape, res.H)
        rimg = load_image(self.ds.ref_path(best), a.max_side)
        return methods, [classical.draw_matches(rimg, r, shown, q, res.ir, res.iq)]


def create_app(rec: Recognizer) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

    @app.get("/")
    def index():
        return PAGE

    @app.get("/info")
    def info():
        return jsonify(images=len(rec.labels), labels=len(set(rec.labels)))

    @app.get("/ref/<int:i>")
    def ref(i):
        if i >= len(rec.labels):
            return "not found", 404
        ok, buf = cv2.imencode(".jpg", load_image(rec.ds.ref_path(i), 240))
        return buf.tobytes(), 200, {"Content-Type": "image/jpeg"}

    @app.post("/recognize")
    def recognize():
        data = request.files["photo"].read() if "photo" in request.files else b""
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if img is None:
            return jsonify(error="This file is not an image OpenCV can read (use JPEG or PNG)."), 400
        methods, images = rec(img)
        enc = ["data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", i)[1]).decode() for i in images]
        return jsonify(methods=methods, images=enc)

    return app


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--embedder", choices=["resnet-gap", "resnet-gem", "dinov2"])
    p.add_argument("--weights", help="checkpoint for the ResNet embedders")
    p.add_argument("--dinov2-name", default="dinov2_vits14")
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--shortlist", type=int, default=20)
    p.add_argument("--nfeatures", type=int, default=2000)
    p.add_argument("--max-side", type=int, default=1024)
    p.add_argument("--ratio", type=float, default=0.8)
    p.add_argument("--ransac-thresh", type=float, default=4.0)
    p.add_argument("--model", choices=["homography", "fundamental"], default="homography")
    p.add_argument("--unique", action="store_true")
    p.add_argument("--min-inliers", type=int, default=15, help="fewer inliers -> unknown")
    p.add_argument("--min-cosine", type=float, default=0.5, help="lower cosine -> unknown (depends on the network)")
    p.add_argument("--cache", default=".cache")
    p.add_argument("--port", type=int, default=5000)
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    create_app(Recognizer(args)).run(port=args.port)
