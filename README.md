# SIFT vs. CNN: Landmark and Book-Cover Matching

Final project for **CSE 429: Computer Vision and Pattern Recognition**.

Given one phone photo of a landmark or a book cover, which item in a reference database is it? We compare two ways of answering:

- **Classical matching:** SIFT / ORB keypoints, Lowe ratio test, RANSAC geometric verification. A reference image scores its number of inliers.
- **Learned embeddings:** one global descriptor per image from ResNet-50 (average or GeM pooling) or DINOv2, compared by cosine similarity.

We measure accuracy, robustness (viewpoint, scale, rotation, lighting, occlusion), cost (query time, index size) and how well each method rejects items that are *not* in the database.

> **Status: work in progress.** Both pipelines, the baselines and the evaluation harness are implemented. The classical code and the harness are tested on synthetic images. The embedding code has not been run yet, and the datasets, experiments and report are still to do (see the [roadmap](#roadmap)).

## Pipeline

```
query photo -> SIFT / ORB keypoints -> ratio-test matches -> RANSAC (homography | fundamental matrix)
                                                              score = number of inliers, per reference image
query photo -> ResNet-50 (GAP | GeM) / DINOv2 -> unit vector -> cosine similarity to every reference vector

reference labels ranked by their best-scoring image -> top-1 = prediction, low top score = "unknown"
```

## Repository layout

```
src/
  data.py         manifests (references.csv / queries.csv) and image loading
  classical.py    SIFT / ORB + ratio test + RANSAC, overlay and match drawing
  embeddings.py   ResNet GAP / GeM and DINOv2 global descriptors (needs torch)
  baselines.py    random ranking, HSV colour histogram
  metrics.py      recall@k, MRR, AUROC (known vs unknown), pessimistic ties
  run_eval.py     evaluate one method on one dataset -> results/
  demo.py         photo in -> best match, keypoint matches and homography overlay out
scripts/make_manifest.py   build the CSV manifests from image folders
tests/test_synthetic.py    smoke tests on synthetic images
data/README.md             where to get each dataset and how to lay it out
report/                    the PDF report goes here
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_synthetic.py                          # no data needed
```

PyTorch is only needed for `resnet-gap`, `resnet-gem` and `dinov2`; the classical methods and the baselines run without it.

## Quick start

Run everything from the repository root. Data layout and downloads: [`data/README.md`](data/README.md).

```bash
# 1. build the manifests (one folder per landmark / book under references/ and queries/)
python scripts/make_manifest.py --root data/own_landmarks

# 2. evaluate a method
python -m src.run_eval --dataset data/own_landmarks --method sift
python -m src.run_eval --dataset data/own_landmarks --method orb
python -m src.run_eval --dataset data/own_landmarks --method resnet-gem --device cuda
python -m src.run_eval --dataset data/own_landmarks --method dinov2 --device cuda
python -m src.run_eval --dataset data/own_landmarks --method hsv       # baseline
python -m src.run_eval --dataset data/own_landmarks --method random    # baseline

# 3. try one photo (classical pipeline): writes demo_out/matches.jpg and demo_out/overlay.jpg
python -m src.demo --dataset data/own_landmarks --query some_photo.jpg
```

Useful options of `run_eval`:

| Option | Meaning |
| --- | --- |
| `--ratio`, `--ransac-thresh`, `--nfeatures`, `--max-side` | SIFT / ORB parameters (Lowe ratio, RANSAC inlier threshold in px, keypoints per image, image size) |
| `--model fundamental` | RANSAC on the fundamental matrix instead of a homography (3D landmarks; use the default for planar book covers) |
| `--image-size`, `--scales` | network input size and multi-scale descriptors |
| `--weights ckpt.pth [--whiten]` | fine-tuned GeM network, e.g. a checkpoint from [cnnimageretrieval-pytorch](https://github.com/filipradenovic/cnnimageretrieval-pytorch); check the missing / unexpected keys it prints |
| `--n-refs N` | database size for the scaling experiment (all true matches are kept, the rest are distractors) |
| `--max-queries N` | random subset of the queries for quick tests |
| `--backend flann` | approximate FLANN matcher for SIFT (exact brute force is the default; FLANN was no faster in a quick test) |

Tune parameters on a separate development manifest, never on the test queries.

## What a run writes

`results/<dataset>/<run>/`

- `metrics.json`: top-1, recall@5, MRR, AUROC of known vs. unknown queries, ms per query (feature extraction + search), index size (MB per 1k reference images), all arguments
- `per_query.csv`: prediction, score and rank of the true label for every query
- `by_tag.csv`: top-1 and recall@5 per value of every condition tag in `queries.csv` (viewpoint, lighting, phone, ...)
- `scores.npy`: the full query x reference score matrix (for the official ROxford / RParis evaluation)

Conventions: a label scores as its best-matching reference image; ties with the true label count against the method (an all-zero score matrix cannot look good); a query whose label is not in `references.csv` is "unknown" and is used for the rejection AUROC, not for top-1.

**Runtime:** exact SIFT matching took about 30 ms per query-reference pair (1-2k keypoints) on the machine this was developed on. ROxford5k (70 queries x ~5k images) is therefore roughly 350k pairs, about 3 hours. Use `--nfeatures 1000`, `--max-queries`, or a CNN shortlist before SIFT re-ranking to cut it. Features and embeddings are cached in `.cache/` (delete it if you change images).

## Results

To be filled in after the experiments.

| Method | SMVS books top-1 | Own landmarks top-1 | ROxford mAP (M / H) | RParis mAP (M / H) | ms / query | MB / 1k refs |
| --- | --- | --- | --- | --- | --- | --- |
| Random | | | | | | |
| HSV histogram | | | | | | |
| SIFT + RANSAC | | | | | | |
| ORB + RANSAC | | | | | | |
| ResNet-50 (GAP) | | | | | | |
| ResNet-50 (GeM, fine-tuned) | | | | | | |
| DINOv2 | | | | | | |

## Report

The report (PDF) goes in [`report/`](report/).

## Roadmap

- [x] SIFT / ORB + ratio test + RANSAC pipeline (homography and fundamental matrix), overlay drawing
- [x] ResNet-50 GAP / GeM and DINOv2 embeddings (not yet run on real data)
- [x] Random and HSV-histogram baselines
- [x] Evaluation harness: top-1 / recall@5 / MRR, unknown-rejection AUROC, per-condition breakdown, latency, index size
- [x] Command-line demo with homography overlay
- [ ] Download the datasets and build the manifests (SMVS books + CD/DVD distractors, ROxford5k / RParis6k, GLDv2 subset)
- [ ] Collect and tag the own landmark photos
- [ ] Run the embedding methods on real data; load the fine-tuned GeM weights
- [ ] Tune parameters on a development split (E3)
- [ ] Main comparison (E1), robustness by condition (E2), scaling with database size (E4), unknown rejection (E5)
- [ ] Official ROxford / RParis mAP evaluation
- [ ] Hybrid re-ranking: CNN shortlist, then SIFT + RANSAC (E6, stretch)
- [ ] Figures: result tables, per-condition charts, success / failure galleries
- [ ] Live demo and 2-minute video
- [ ] Report PDF, poster and slides

## Team

| Name | Contribution |
| --- | --- |
| | |

## References

1. L. Zheng, Y. Yang, Q. Tian. SIFT Meets CNN: A Decade Survey of Instance Retrieval. TPAMI 2018.
2. Y. Jin et al. Image Matching across Wide Baselines: From Paper to Practice. IJCV 2020.
3. D. G. Lowe. Distinctive Image Features from Scale-Invariant Keypoints. IJCV 2004.
4. E. Rublee et al. ORB: An Efficient Alternative to SIFT or SURF. ICCV 2011.
5. M. A. Fischler, R. C. Bolles. Random Sample Consensus. Communications of the ACM 1981.
6. K. He et al. Deep Residual Learning for Image Recognition. CVPR 2016.
7. A. Babenko et al. Neural Codes for Image Retrieval. ECCV 2014.
8. F. Radenovic, G. Tolias, O. Chum. Fine-tuning CNN Image Retrieval with No Human Annotation. TPAMI 2018.
9. M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR 2024.
10. F. Radenovic et al. Revisiting Oxford and Paris: Large-Scale Image Retrieval Benchmarking. CVPR 2018.
11. S. Gaisbauer et al. To Glue or Not to Glue? Classical vs Learned Image Matching for Mobile Mapping Cameras to Textured Semantic 3D Building Models. ISPRS Annals 2025 (arXiv:2505.17973).
12. V. Chandrasekhar et al. The Stanford Mobile Visual Search Data Set. MMSys 2011.
13. T. Weyand et al. Google Landmarks Dataset v2: A Large-Scale Benchmark for Instance-Level Recognition and Retrieval. CVPR 2020.
