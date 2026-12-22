# Live demo (about 3 minutes)

## Before the talk

1. From the repository root: `pip install -r requirements.txt`. With an NVIDIA GPU, install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/>.
2. Start `python run_demo.py --cnn` and leave it running. The first run downloads the network weights (~100 MB). Every start computes the 150 reference descriptors, which took about 2 minutes on a CPU.
3. Keep `report/video.mp4` open as a backup.

Without PyTorch, `python run_demo.py` shows the SIFT column only.

## What to upload

Files are in `demo_data/sample_queries/`. The answers below are what the demo returned with `--cnn` in our test run.

| File | SIFT + RANSAC | ResNet-50 GeM | Hybrid | Point to make |
| --- | --- | --- | --- | --- |
| `easy_3.jpg` | correct (227 inliers) | correct | correct | SIFT shows *why*: the match lines and the outline |
| `easy_1.jpg` | correct (45 inliers) | "unknown" (cosine 0.68) | correct | geometric evidence gives confidence the descriptor alone lacks |
| `hard_7.jpg` | "unknown" (10 inliers) | "unknown" | "unknown" | the limits of both |
| `unknown_8.jpg` | "unknown" | "unknown" | "unknown" | a place that is not in the database is rejected |

The webcam button takes a live photo. The database holds 50 landmarks, so anything else should come back as "unknown". We have not tried webcam capture with a physical camera.

## Say this too

These ten photos were picked to show the interface, and six of them because SIFT gets them right. They are not evidence that SIFT is better. On the 350 test queries ResNet-50 GeM is right 46.6% of the time and SIFT + RANSAC 24.6% (see the report).
