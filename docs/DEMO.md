# Live demo (about 3 minutes)

## Before the talk

1. From the repository root: `pip install -r requirements.txt`. With an NVIDIA GPU, install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/>.
2. Start `python run_demo.py --cnn` and leave it running. The first run downloads DINOv2 (about 90 MB, needs internet). Every start computes the 150 reference descriptors, which took under 2 minutes on a CPU.
3. Keep `report/video.mp4` open as a backup.

Without PyTorch, `python run_demo.py` shows the SIFT column only.

## What to upload

Files are in `demo_data/sample_queries/`. The answers below are what the demo returned with `--cnn` in our test run.

| File | SIFT + RANSAC | DINOv2 | Hybrid | Point to make |
| --- | --- | --- | --- | --- |
| `easy_3.jpg` | correct (227 inliers) | correct | correct | SIFT shows *why*: the match lines and the outline |
| `hard_6.jpg` | "unknown" (9 inliers) | correct (cosine 0.74) | correct | the network recognizes a view that keypoints cannot link |
| `easy_5.jpg` | correct (23 inliers) | "unknown" (cosine 0.41, right label ranked first) | correct | geometric evidence adds confidence the descriptor lacks |
| `hard_7.jpg` | "unknown" | "unknown" | "unknown" | the limits of both |
| `unknown_8.jpg` | "unknown" | "unknown" | "unknown" | a place that is not in the database is rejected |

The webcam button takes a live photo. The database holds 50 landmarks, so anything else should come back as "unknown". We have not tried webcam capture with a physical camera.

## Say this too

These ten photos were picked to show the interface (by their SIFT results), so they do not measure anything. On the 350 test queries DINOv2 is right 70.6% of the time and SIFT + RANSAC 24.6% (see the report). DINOv2's training data was gathered with Google Landmarks among its sources, so its figure may be optimistic.
