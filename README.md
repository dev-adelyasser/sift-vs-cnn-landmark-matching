# SIFT vs. CNN: Landmark and Book-Cover Matching

Final project for **CSE 429: Computer Vision and Pattern Recognition**.

Given one phone photo of a landmark or a book cover, which item in a reference database is it? We compare two ways of answering:

- **Classical matching:** SIFT / ORB keypoints, Lowe ratio test, RANSAC geometric verification. A reference image scores its number of inliers.
- **Learned embeddings:** one global descriptor per image from ResNet-50 (average or GeM pooling) or DINOv2, compared by cosine similarity.

We measure accuracy, robustness (viewpoint, scale, rotation, lighting, occlusion), cost (query time, index size) and how well each method rejects items that are *not* in the database.

**Summary (1 page):** [`report/summary.pdf`](report/summary.pdf) · **Live demo:** `python run_demo.py` ([guide](docs/DEMO.md)) · **Report:** [`report/report.pdf`](report/report.pdf) · **Poster:** [`report/poster.pdf`](report/poster.pdf) · **Slides:** [`report/slides.pptx`](report/slides.pptx) · **Video:** [`report/video.mp4`](report/video.mp4) · **Starter audit:** [`docs/AUDIT.md`](docs/AUDIT.md)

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
  data.py          manifests (references.csv / queries.csv) and image loading
  classical.py     SIFT / ORB + ratio test + one-to-one filter + RANSAC / USAC
  embeddings.py    ResNet GAP / GeM and DINOv2 global descriptors (needs torch)
  baselines.py     random ranking, HSV colour histogram
  metrics.py       recall@k, MRR, AUROC (known vs unknown), pessimistic ties
  run_eval.py      evaluate one method (including `hybrid`) on one dataset -> results/
  revisitop.py     official ROxford / RParis mAP protocols
  demo.py          command line: photo in -> best match, matches and overlay out
  webapp.py        browser demo: upload or webcam, all methods side by side
scripts/
  prepare_gldv2.py, make_controlled.py    build the datasets used in the report
  prepare_smvs.py, prepare_revisitop.py   manifests for SMVS and ROxford / RParis
  make_manifest.py                        manifests for your own photo folders
  run_experiments.py                      E1-E6
  make_figures.py                         tables, charts, teaser, galleries
demo_data/         small database and sample photos for the live demo
report/            summary.pdf, report.pdf, poster.pdf, slides.pptx, video.mp4 and their sources and build scripts
run_demo.py        one-command live demo (docs/DEMO.md)
results/           metrics.json and per_query.csv of every run, summary tables in results/tables
configs/           the parameter values selected on the development set
tests/             smoke tests on synthetic images
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_synthetic.py                          # no data needed
```

PyTorch is only needed for `resnet-gap`, `resnet-gem` and `dinov2`; the classical methods and the baselines run without it.

## Reproduce the report

Run everything from the repository root (Python 3.10+). Download the ImageNet weights first ([`weights/README.md`](weights/README.md)).

```bash
python scripts/prepare_gldv2.py --work data/gldv2_raw --out data --shards 16   # ~17 GB download
python scripts/make_controlled.py --source data/gldv2_scale --out data/controlled
export USE_DINOV2=1                                     # include DINOv2; Windows: set USE_DINOV2=1
python scripts/run_experiments.py e3 select hybrid     # parameters, development set only
python scripts/run_experiments.py e1 e2                # main comparison and robustness (--force to repeat)
python scripts/run_experiments.py e4                   # scaling (close other programs: it measures time)
python scripts/run_revisitop.py                         # ROxford / RParis, see data/README.md
python scripts/make_figures.py
python report/build_report.py                          # needs Chrome or Chromium
python report/build_slides.py --video                  # video needs LibreOffice, poppler and ffmpeg
```

The full batch took a few hours on 4 CPU cores without a GPU.

## Demo

The quickest way is `python run_demo.py` (SIFT only, no download) or `python run_demo.py --cnn` (SIFT, DINOv2 and hybrid side by side). Both use the 150-image database and sample photos in [`demo_data/`](demo_data/README.md); [`docs/DEMO.md`](docs/DEMO.md) is a short script for presenting it. The same by hand:

```bash
python -m src.webapp --dataset demo_data --max-side 800 --unique --ransac-thresh 12
# then open http://127.0.0.1:5000 and upload a file from demo_data/sample_queries/
```

With the full test set and the network:

```bash
python -m src.webapp --dataset data/gldv2_test --embedder dinov2 --dinov2-name dinov2_vits14 \
    --image-size 512 --max-side 800 --unique --ransac-thresh 12 --shortlist 10 --min-inliers 12 --min-cosine 0.57
# open http://127.0.0.1:5000 ; drop --embedder ... for the SIFT-only demo (no torch needed)

python -m src.demo --dataset data/gldv2_test --query some_photo.jpg      # command line, writes demo_out/
```

Useful options of `run_eval`:

| Option | Meaning |
| --- | --- |
| `--ratio`, `--ransac-thresh`, `--nfeatures`, `--max-side` | SIFT / ORB parameters (Lowe ratio, RANSAC inlier threshold in px, keypoints per image, image size) |
| `--unique`, `--solver`, `--count-baseline` | one match per query keypoint; `usac` (default) or classic `ransac`; also write the no-RANSAC baseline |
| `--method hybrid --shortlist K --min-inliers M` | embedding top K re-ranked by SIFT + RANSAC |
| `--model fundamental` | RANSAC on the fundamental matrix instead of a homography (3D landmarks; use the default for planar book covers) |
| `--image-size`, `--scales` | network input size and multi-scale descriptors |
| `--weights ckpt.pth [--whiten]` | fine-tuned GeM network, e.g. a checkpoint from [cnnimageretrieval-pytorch](https://github.com/filipradenovic/cnnimageretrieval-pytorch); check the missing / unexpected keys it prints |
| `--n-refs N` | database size for the scaling experiment (all true matches are kept, the rest are distractors) |
| `--max-queries N` | random subset of the queries for quick tests |
| `--backend flann` | approximate FLANN matcher for SIFT (`blas`, the default, and `bf` are exact and give the same matches; `flann` is approximate) |

Tune parameters on a separate development manifest, never on the test queries.

## What a run writes

`results/<dataset>/<run>/`

- `metrics.json`: top-1, recall@5, MRR, AUROC of known vs. unknown queries, ms per query (feature extraction + search), index size (MB per 1k reference images), all arguments
- `per_query.csv`: prediction, score and rank of the true label for every query
- `by_tag.csv`: top-1 and recall@5 per value of every condition tag in `queries.csv` (viewpoint, lighting, phone, ...)
- `scores.npy`: the full query x reference score matrix (for the official ROxford / RParis evaluation)

Conventions: a label scores as its best-matching reference image; ties with the true label count against the method (an all-zero score matrix cannot look good); a query whose label is not in `references.csv` is "unknown" and is used for the rejection AUROC, not for top-1.

Features and embeddings are cached in `.cache/`.

## Results

Landmark test (GLDv2 subset, 350 known and 150 unknown queries), one CPU thread:

| Method | Top-1 (%) | Recall@5 (%) | AUROC known vs. unknown | ms / query* | MB / 1k refs |
| --- | --- | --- | --- | --- | --- |
| SIFT + RANSAC | 24.6 | 35.4 | 0.63 | 2,122 | 245.6 |
| ORB + RANSAC | 14.9 | 24.0 | 0.57 | 3,407 | 76.8 |
| ResNet-50 GAP | 39.7 | 66.6 | 0.64 | 224 | 8.2 |
| ResNet-50 GeM | 46.6 | 74.3 | 0.71 | 886 | 8.2 |
| GeM fine-tuned | 60.3 | 80.0 | 0.72 | 823 | 8.2 |
| DINOv2 | 70.6 | 89.4 | 0.90 | 687 | 1.5 |
| Hybrid | 71.1 | 89.4 | 0.91 | 820 | 247.1 |
| SIFT matches, no RANSAC | 16.6 | 28.6 | 0.60 | |  |
| ORB matches, no RANSAC | 12.9 | 24.6 | 0.54 | |  |
| HSV histogram | 13.1 | 33.7 | 0.61 | 5 | 2.0 |
| Random | 2.3 | 7.7 | 0.52 | |  |

\* measured with several runs in parallel; clean latency against database size is experiment E4 in the report.

DINOv2's training data was gathered with Google Landmarks among its sources, so its scores on this set may be optimistic (report, Section 2.2).

On the controlled set (flat posters, simulated rotation, tilt, scale, darkness, blur, occlusion; 1,500 queries) SIFT + RANSAC is right 83.5% of the time, the hybrid 80.3%, DINOv2 62.1% and ImageNet GeM 38.0%; the order reverses in near darkness. Charts and analysis: [`report/report.pdf`](report/report.pdf); raw tables: [`results/tables/`](results/tables).

mAP (%) on the Revisited Oxford and Paris benchmarks (official protocols, 70 queries each; Easy / Medium / Hard):

| Method | ROxford E | ROxford M | ROxford H | RParis E | RParis M | RParis H |
| --- | --- | --- | --- | --- | --- | --- |
| SIFT + RANSAC | 54.8 | 45.2 | 28.0 | 61.6 | 41.1 | 16.5 |
| ResNet-50 GAP | 25.1 | 19.0 | 5.0 | 62.8 | 50.3 | 28.4 |
| ResNet-50 GeM | 35.5 | 26.4 | 8.8 | 60.3 | 49.1 | 28.4 |
| GeM fine-tuned | 72.2 | 55.0 | 31.2 | 87.6 | 71.4 | 49.2 |
| DINOv2 | 72.8 | 60.3 | 40.1 | 92.1 | 83.4 | 66.8 |
| Hybrid | 73.3 | 61.0 | 41.6 | 92.2 | 83.4 | 66.8 |
| HSV histogram | 2.3 | 2.8 | 1.0 | 8.7 | 8.0 | 3.4 |
| Random | 0.9 | 1.6 | 0.8 | 1.7 | 4.0 | 2.5 |

## Scope

The results do not cover two things the proposal names, and no numbers are reported for them:

- SMVS book covers and CD / DVD distractors: `scripts/prepare_smvs.py` (file naming unverified).
- Own landmark photos: [`data/own_landmarks/`](data/own_landmarks/README.md).

## Team

| Name | Contribution |
| --- | --- |
| Adel Yasser (120230219) | [to fill in] |
| [team member] | [to fill in] |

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
