# Data

The public datasets are too big for git (see `.gitignore`): download each one into its own folder here.

## Layout

```
data/<name>/
  references.csv     path,label
  queries.csv        path,label[,x1,y1,x2,y2][,tag columns ...]
  ... images, in any folder structure below ...
```

- `path` is relative to the dataset folder.
- `label` identifies the landmark or book. Several reference images may share a label.
- A query whose label does not occur in `references.csv` is **unknown** (used for the rejection experiment).
- Extra query columns (for example `viewpoint,lighting,phone`) are **condition tags**; every run writes top-1 and recall@5 per tag value to `by_tag.csv`.
- `x1,y1,x2,y2` is an optional crop box applied to a query (ROxford / RParis queries).

`scripts/make_manifest.py` builds both CSVs from folders:

```bash
# one folder per item: references/<label>/*.jpg and queries/<label>/*.jpg
python scripts/make_manifest.py --root data/own_landmarks

# labels taken from file names with a regex; extra reference folders without queries as distractors
python scripts/make_manifest.py --root data/smvs --refs book_refs --queries book_queries \
    --label-regex "^(\d+)" --distractors cd_refs dvd_refs
```

Keep ~20% of the landmarks in a separate development manifest (for example `data/own_landmarks_dev/`) and tune parameters only there. Running `make_manifest.py` again keeps the tag columns you added to `queries.csv`.

## Datasets

**SMVS, book covers (plus CD / DVD covers as distractors).** Phone photos of book covers (several camera models) against clean catalogue images.
Original page: <https://web.cs.wpi.edu/~claypool/mmsys-dataset/2011/stanford/index.html>, also in the Stanford Digital Repository: <http://purl.stanford.edu/rb470rw0983>. Papers that use the book set describe 101 titles with about four phone queries each.
Unpack it into `data/smvs_raw/` and run

```bash
python scripts/prepare_smvs.py --smvs data/smvs_raw --out data
```

which writes `smvs_books/` (test, with CD / DVD distractors, unknown queries and a `phone` tag) and `smvs_books_dev/` (20% of the titles). It assumes that a title has the same number in every folder (`Reference/012.jpg`, `Canon/012.jpg`) and stops when the files do not look like that.

**ROxford5k / RParis6k (Revisited Oxford and Paris).** <https://cmp.felk.cvut.cz/revisitop>: images, ground truth (`gnd_roxford5k.pkl`, `gnd_rparis6k.pkl`) and the official evaluation code (Medium and Hard protocols, 70 queries each).
The ground truth is a list of positive images per query, not a label, so the label metrics of this repo do not apply. Instead: give every database image its own label in `references.csv`, list the queries with their crop boxes (`x1,y1,x2,y2`) in `queries.csv`, run any method, and evaluate `scores.npy`. In practice:

```bash
python scripts/prepare_revisitop.py --root data/roxford5k --gnd gnd_roxford5k.pkl --images jpg
python -m src.run_eval --dataset data/roxford5k --method resnet-gem --weights weights/resnet50_a1_0.pth
python -m src.revisitop --gnd data/roxford5k/gnd_roxford5k.pkl --scores results/roxford5k/<run>/scores.npy
```

`src/revisitop.py` implements the official Easy / Medium / Hard protocols (mAP, mP@10).

**GLDv2 subset.** <https://github.com/cvdfoundation/google-landmark>: the annotations are CC BY 4.0. One command builds the three sets used in the report (downloads about 17 GB, keeps about 1 GB):

```bash
python scripts/prepare_gldv2.py --work data/gldv2_raw --out data --shards 16
python scripts/make_controlled.py --source data/gldv2_scale --out data/controlled
```

- `gldv2_test/`: 50 landmarks, 150 references, 350 queries of known landmarks and 150 of unknown ones
- `gldv2_dev/`: 20 other landmarks, for parameter tuning only
- `gldv2_scale/`: the test references plus distractors, 5,000 images in total
- `controlled/`: 60 photos rendered into scenes with one simulated condition at a time (rotation, tilt, scale, brightness, blur, occlusion)

The images are CC BY; `attribution.csv` in each folder names author and license.

## Own landmark photos (`data/own_landmarks/`)

Protocol:

1. About 20 landmarks that the team can reach (campus and city buildings or monuments), at least 10 photos each, taken with at least 2 different phones.
2. Vary viewpoint (frontal, 30-45 degrees to the left and right), distance (near, far), time of day (morning, afternoon, evening) and occlusion (none, partial: people, trees, vehicles).
3. Put 2-3 frontal photos per landmark in `references/<landmark>/`, the rest in `queries/<landmark>/`.
4. Photograph some buildings that are **not** references and put them in `queries/__unknown__/`.
5. Run `scripts/make_manifest.py`, then add one column per condition to `queries.csv`:

```
path,label,viewpoint,distance,time_of_day,occlusion,phone
queries/landmark_01/IMG_0412.jpg,landmark_01,oblique,near,evening,none,phone_a
```

Avoid identifiable faces. Downscale the photos to about 1600 px on the longer side before committing them, so the repository stays small.
