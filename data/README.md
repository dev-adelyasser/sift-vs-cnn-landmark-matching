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

Keep ~20% of the queries in a separate development manifest (for example `data/own_landmarks_dev/`) and tune parameters only there.

## Datasets

**SMVS, book covers (plus CD / DVD covers as distractors).** Phone photos of book covers (several camera models) against clean catalogue images.
Original page: <https://web.cs.wpi.edu/~claypool/mmsys-dataset/2011/stanford/index.html>, also in the Stanford Digital Repository: <http://purl.stanford.edu/rb470rw0983>. Papers that use the book set describe 101 titles with about four phone queries each.
The folder and file names inside the download were not checked when this repo was written. Look at them first, then choose `--label-regex` (or `--label-from`) so that a title's reference image and its queries get the same label, and pass the CD / DVD reference folders to `--distractors`.

**ROxford5k / RParis6k (Revisited Oxford and Paris).** <https://cmp.felk.cvut.cz/revisitop>: images, ground truth (`gnd_roxford5k.pkl`, `gnd_rparis6k.pkl`) and the official evaluation code (Medium and Hard protocols, 70 queries each).
The ground truth is a list of positive images per query, not a label, so the label metrics of this repo do not apply. Instead: give every database image its own label in `references.csv`, list the queries with their crop boxes (`x1,y1,x2,y2`) in `queries.csv`, run any method, and evaluate `scores.npy` with the official code, using `ranks = np.argsort(-scores, axis=1).T` (database images x queries).

**GLDv2 subset.** <https://github.com/cvdfoundation/google-landmark>: the annotations are CC BY 4.0. Pick about 50 landmarks with about 20 images each from the annotation CSVs, download only those images, and put them in one folder per landmark. Split each landmark into references and queries.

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
