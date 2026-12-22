# Own landmark photos (extension)

This folder is empty: no own photos are part of the reported results. To add them:

1. Follow the protocol in [`../README.md`](../README.md#own-landmark-photos-dataown_landmarks): `references/<landmark>/`, `queries/<landmark>/`, `queries/__unknown__/`.
2. `python scripts/make_manifest.py --root data/own_landmarks`, then add the tag columns to `queries.csv`.
3. `python scripts/run_experiments.py e1 --test data/own_landmarks` and `python scripts/make_figures.py`.

The new rows and figures (`e1_main`, `e2_own_landmarks_tags`, galleries) appear by themselves.
