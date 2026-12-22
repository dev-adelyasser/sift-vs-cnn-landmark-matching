# Report, poster, slides, video

| File | Built by |
| --- | --- |
| `summary.pdf` (1 page), `report.pdf`, `poster.pdf` (A0) | `python report/build_report.py` from `src/*.html` |
| `slides.pptx` (speaker notes included) | `python report/build_slides.py` |
| `video.mp4` (2 minutes, captions, silent), `video_script.md` | `python report/build_slides.py --video` |

`python scripts/make_figures.py` must run first: all figures and numbers come from `results/`.
