# Audit of the starter repository

State of the code that was handed over (15 files), and what happened to every gap. "Unverified" means nobody has run it on real data yet.

| Item | Starter | Now |
| --- | --- | --- |
| Classical pipeline (`src/classical.py`) | DONE, tested on synthetic images | faster exact matcher, one-to-one matches, USAC solver |
| Embeddings (`src/embeddings.py`) | PARTIAL, never run | run on real photos; checkpoint loader fixed. DINOv2 and fine-tuned GeM: see README, "Scope" |
| Baselines (`src/baselines.py`) | PARTIAL, no "matches without RANSAC" | `--model none` / `--count-baseline` |
| Evaluation harness (`src/run_eval.py`, `src/metrics.py`) | DONE | run names no longer collide, caches safe for parallel runs |
| Command-line demo (`src/demo.py`) | DONE, classical only | unchanged |
| Manifest builder (`scripts/make_manifest.py`) | DONE | keeps hand-added condition tags |
| E6 hybrid re-ranking | MISSING | `--method hybrid` in `src/run_eval.py` |
| ROxford / RParis mAP | MISSING | `src/revisitop.py`, `scripts/prepare_revisitop.py`: tested on toy rankings, unverified on the real benchmark |
| Plotting scripts | MISSING | `scripts/make_figures.py` |
| Live demo | MISSING | `src/webapp.py` (photo upload and webcam) |
| Datasets, dev split | MISSING | GLDv2 test / dev / 5,000-image sets and a controlled robustness set, built by script |
| SMVS book covers | MISSING | `scripts/prepare_smvs.py`: unverified, not run on the real data |
| Own landmark photos | MISSING | placeholder folder, no photos |
| Results E1-E6, report, poster, slides, video | MISSING | `results/`, `report/` |

## Bugs found and fixed

1. **Degenerate homographies.** Matching runs reference to query, so many reference keypoints can share one query keypoint. A homography that squeezes the reference onto that point counts them all as inliers. `--unique` keeps the closest match per query keypoint.
2. **Silent random network.** `load_checkpoint` used `strict=False` and only printed a note, so a file with other key names left the ResNet untrained. It now maps torchvision key names and stops if any weight is missing.
3. **Results overwritten.** Runs with different checkpoints, multi-scale settings, whitening or `--max-queries` shared a folder name.
4. **Lost tags.** Re-running `make_manifest.py` deleted condition columns added by hand to `queries.csv`.
5. **Corrupt caches.** Two runs in parallel could read a half-written feature file. Files are now renamed into place.
6. **Results ignored by git.** `.gitignore` excluded all of `results/`; now only the large `scores.npy` files are excluded.
7. **Whitening.** The learned whitening of the public GeM checkpoints is stored in their metadata, where the old code never looked (covered by a test with a synthetic checkpoint; no results are reported for fine-tuned networks).

## Assumptions that remain untested

- SMVS file naming (`Reference/012.jpg` pairs with `Canon/012.jpg`). The script stops if it does not hold.
- The order of ROxford / RParis score rows relies on `imlist` / `qimlist`, as documented by the authors.
- Webcam capture in the browser was not tested with a physical camera; photo upload was.
