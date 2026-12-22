# Demo database

150 reference photos of 50 landmarks and 10 sample queries (6 SIFT gets right with many inliers, 2 it gets wrong,
2 of places that are not in the database), taken from the landmark test set. Images: Google Landmarks Dataset v2,
CC BY; authors and licenses in `attribution.csv`. The samples were chosen to show the demo, not to measure anything.

```bash
python run_demo.py          # or: python run_demo.py --cnn
python -m src.webapp --dataset demo_data --max-side 800 --unique --ransac-thresh 12
```
