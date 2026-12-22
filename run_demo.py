"""One-command live demo on demo_data/: starts the web app and opens the browser.

    python run_demo.py          # SIFT + RANSAC (no PyTorch needed)
    python run_demo.py --cnn    # SIFT, ResNet-50 GeM and the hybrid side by side

--cnn needs PyTorch and uses an NVIDIA GPU if PyTorch sees one. The first run downloads the network weights (~100 MB).
"""
import argparse
import os
import threading
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights" / "resnet50_a1_0.pth"
URL = ("https://github.com/huggingface/pytorch-image-models/releases/download/"
       "v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cnn", action="store_true", help="also run the network and the hybrid")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    from src.webapp import Recognizer, create_app, parse_args

    argv = ["--dataset", "demo_data", "--max-side", "800", "--unique", "--ransac-thresh", "12"]
    if a.cnn:
        if not WEIGHTS.exists():
            print("downloading network weights ...")
            WEIGHTS.parent.mkdir(exist_ok=True)
            part = WEIGHTS.with_suffix(".part")
            urllib.request.urlretrieve(URL, part)
            part.replace(WEIGHTS)
        argv += ["--embedder", "resnet-gem", "--weights", str(WEIGHTS), "--image-size", "768",
                 "--shortlist", "10", "--min-inliers", "12", "--min-cosine", "0.76"]
    print("preparing the 150 reference photos ...")
    app = create_app(Recognizer(parse_args(argv)))
    url = f"http://127.0.0.1:{a.port}"
    print("open", url, "and upload a photo from demo_data/sample_queries/ (Ctrl+C stops)")
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    app.run(port=a.port)


if __name__ == "__main__":
    main()
