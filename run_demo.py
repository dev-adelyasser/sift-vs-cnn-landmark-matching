"""One-command live demo on demo_data/: starts the web app and opens the browser.

    python run_demo.py          # SIFT + RANSAC (no PyTorch needed)
    python run_demo.py --cnn    # SIFT, DINOv2 and the hybrid side by side

--cnn needs PyTorch and uses an NVIDIA GPU if PyTorch sees one. The first run downloads DINOv2 through torch.hub
(about 90 MB, needs internet). The cut-offs for "unknown" come from the development set.
"""
import argparse
import os
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent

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
        argv += ["--embedder", "dinov2", "--dinov2-name", "dinov2_vits14", "--image-size", "512",
                 "--shortlist", "10", "--min-inliers", "12", "--min-cosine", "0.57"]
    print("preparing the 150 reference photos ...")
    app = create_app(Recognizer(parse_args(argv)))
    url = f"http://127.0.0.1:{a.port}"
    print("open", url, "and upload a photo from demo_data/sample_queries/ (Ctrl+C stops)")
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    app.run(port=a.port)


if __name__ == "__main__":
    main()
