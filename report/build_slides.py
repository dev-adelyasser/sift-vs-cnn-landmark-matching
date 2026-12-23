"""Build report/slides.pptx and, if LibreOffice, pdftoppm and ffmpeg are installed, report/video.mp4.

    python report/build_slides.py            # slides only
    python report/build_slides.py --video    # slides + 2-minute captioned video

Numbers come from results/tables through the same helper as the report. The video has on-screen captions and a
silent audio track; read report/video_script.md over it to add a voice.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_report import fill  # noqa: E402

INK, MUTED, BLUE = RGBColor(25, 25, 25), RGBColor(95, 95, 95), RGBColor(37, 125, 224)
FIG = HERE / "figures"
W, H = 13.333, 7.5

# (title, bullet points, figure, seconds in the video, caption = what the speaker says)
SLIDES = [
    ("SIFT vs. CNN: which photo matcher, when?", ["CSE 429 final project, Fall 2026", "Adel Yasser (120230219) · [other team members]"],
     "teaser_gldv2_test", 10, "Given one phone photo, which landmark or object is it? We compare classical matching with CNN descriptors."),
    ("The problem", ["Input: one query photo and a labelled reference database",
                     "Output: top-5 labels with a score, or \"unknown\"", "Challenges: viewpoint, scale, rotation, light, occlusion, clutter"],
     "teaser_gldv2_test", 10, "The answer is one specific place, not a category, and the query never looks exactly like the references."),
    ("Three pipelines", ["Classical: SIFT / ORB keypoints → ratio test → one-to-one → RANSAC; score = inliers",
                         "Learned: ResNet-50 (ImageNet or fine-tuned for retrieval) and DINOv2 → cosine similarity",
                         "Hybrid: DINOv2 top-10 re-ranked by SIFT + RANSAC",
                         "All parameters chosen on 20 separate development landmarks"],
     None, 15, "SIFT counts geometrically consistent keypoint matches. The network gives one vector per image. The hybrid does both."),
    ("Two fixes that mattered",
     ["Many-to-one matches let a degenerate homography fake inliers: keep one match per query keypoint (dev top-1 {{v:e3|SIFT + RANSAC@unique@False|top1}}% → {{v:e3|SIFT + RANSAC@unique@True|top1}}%)",
      "USAC instead of the classic RANSAC loop: {{v:e3|SIFT + RANSAC@solver@ransac|query_ms}} → {{v:e3|SIFT + RANSAC@solver@usac|query_ms}} ms per query",
      "Exact matching as a block matrix product: same matches, about 5× faster"],
     "e3_sweeps", 10, "Two fixes made the classical pipeline both much more accurate and much faster."),
    ("Real landmarks: the networks win", ["DINOv2 {{v:Landmarks|DINOv2|top1}}% · fine-tuned GeM {{v:Landmarks|GeM fine-tuned|top1}}% · ImageNet GeM {{v:Landmarks|ResNet-50 GeM|top1}}% · SIFT {{v:Landmarks|SIFT + RANSAC|top1}}% · HSV baseline {{v:Landmarks|HSV histogram|top1}}%",
                                          "350 queries, 50 landmarks, 3 references each. DINOv2 may have seen such photos in its (unlabelled) training",
                                          "Public benchmarks, Medium mAP (ROxford / RParis): DINOv2 {{v:roxpar|DINOv2|roxf_M}} / {{v:roxpar|DINOv2|rpar_M}} · fine-tuned GeM {{v:roxpar|GeM fine-tuned|roxf_M}} / {{v:roxpar|GeM fine-tuned|rpar_M}} · SIFT {{v:roxpar|SIFT + RANSAC|roxf_M}} / {{v:roxpar|SIFT + RANSAC|rpar_M}}"],
     "e1_main", 15, "On real landmarks seen from very different positions, the networks clearly beat SIFT, and DINOv2 is best."),
    ("Flat objects, controlled conditions: SIFT wins", ["Rotation, scale, occlusion: SIFT holds where the networks fail",
                                                        "Darkness is the exception: at 6% brightness DINOv2 {{v:e2|DINOv2@brightness@0.06}}%, SIFT {{v:e2|SIFT + RANSAC@brightness@0.06}}%"],
     "e2_robustness", 18, "Changing one condition at a time, SIFT is far more robust, except in near darkness, where the networks hold on."),
    ("Cost as the database grows", ["CNN search is one matrix product; SIFT matches every reference",
                                    "At 5,000 images: SIFT {{v:e4|SIFT + RANSAC@5000|query_ms}} ms, DINOv2 {{v:e4|DINOv2@5000|query_ms}} ms per query (1 CPU thread)"],
     "e4_scaling", 12, "The network's query time stays flat while classical matching grows linearly. SIFT, however, loses less accuracy to distractors."),
    ("Saying \"unknown\"", ["AUROC: hybrid {{v:e5|Hybrid|auroc}}, DINOv2 {{v:e5|DINOv2|auroc}}, fine-tuned GeM {{v:e5|GeM fine-tuned|auroc}}, SIFT {{v:e5|SIFT + RANSAC|auroc}}",
                            "Not reliable enough to run unattended"],
     "e5_rejection", 8, "Rejecting unknown places is hard. The hybrid does best."),
    ("Success and failure", ["Only SIFT (rare): a detail stored sideways",
                             "Only DINOv2: another wall of the same site, night against day", "Both fail: ruins, details no reference shows"],
     "gallery_gldv2_test", 10, "The two methods succeed on different photos, which is the case for combining them."),
    ("Take-away", ["Flat, textured object: use SIFT + RANSAC", "3D landmark, or a large database that must answer fast: retrieve with a CNN",
                   "Verify the top results geometrically; the shortlist is the limit",
                   "Future work: book covers, own photos, rotation and scale augmentation",
                   "Live demo: python run_demo.py --cnn"],
     None, 12, "Retrieve with a network, verify with geometry. No single method wins everywhere. Thank you."),
]


def text(slide, x, y, w, h, paragraphs, size, color=INK, bold=False):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    for i, t in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = t
        p.space_after = Pt(size * 0.45)
        p.font.size, p.font.bold, p.font.color.rgb, p.font.name = Pt(size), bold, color, "Inter"


def picture(slide, path, x, y, w, h):
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    slide.shapes.add_picture(str(path), Inches(x + (w - iw * s) / 2), Inches(y + (h - ih * s) / 2), Inches(iw * s), Inches(ih * s))


def build(path, captions=False):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    for title, bullets, fig, _, caption in SLIDES:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Emu(91440))
        bar.fill.solid()
        bar.fill.fore_color.rgb = BLUE
        bar.line.fill.background()
        text(slide, 0.6, 0.35, 12.1, 0.8, [title], 32, bold=True)
        bullets = [fill(b) for b in bullets]
        bottom = 6.45 if captions else 7.25
        png = FIG / f"{fig}.png" if fig else None
        if png and png.exists():
            iw, ih = Image.open(png).size
            if iw / ih > 1.75:                                   # wide figure: text above
                text(slide, 0.6, 1.2, 12.1, 1.3, bullets, 17)
                picture(slide, png, 0.6, 2.55, 12.1, bottom - 2.55)
            else:
                text(slide, 0.6, 1.45, 4.6, 4.8, bullets, 19)
                picture(slide, png, 5.4, 1.3, 7.4, bottom - 1.3)
        else:
            text(slide, 0.9, 1.8, 11.5, 4.5, bullets, 24)
        if captions:
            box = slide.shapes.add_shape(1, 0, Inches(6.6), prs.slide_width, Inches(0.9))
            box.fill.solid()
            box.fill.fore_color.rgb = INK
            box.line.fill.background()
            text(slide, 0.5, 6.68, 12.3, 0.8, [fill(caption)], 18, color=RGBColor(255, 255, 255))
        else:
            slide.notes_slide.notes_text_frame.text = fill(caption)
    prs.save(path)
    print("wrote", path)


def video():
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not (office and shutil.which("pdftoppm") and shutil.which("ffmpeg")):
        raise SystemExit("the video needs LibreOffice, pdftoppm and ffmpeg")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        build(tmp / "v.pptx", captions=True)
        subprocess.run([office, "--headless", "--convert-to", "pdf", "--outdir", str(tmp), str(tmp / "v.pptx")], check=True,
                       capture_output=True)
        subprocess.run(["pdftoppm", "-png", "-scale-to-x", "1920", "-scale-to-y", "1080", str(tmp / "v.pdf"), str(tmp / "s")], check=True)
        frames = sorted(tmp.glob("s-*.png"))
        lines = "".join(f"file '{f.as_posix()}'\nduration {s[3]}\n" for f, s in zip(frames, SLIDES)) + f"file '{frames[-1].as_posix()}'\n"
        (tmp / "list.txt").write_text(lines)
        total = sum(s[3] for s in SLIDES)
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-f", "lavfi", "-i",
                        "anullsrc=r=44100:cl=mono", "-vf", "fps=10,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-c:a", "aac", "-b:a", "32k", "-t", str(total), str(HERE / "video.mp4")], check=True,
                       capture_output=True)
    script = ["# Narration for the 2-minute video", ""]
    t = 0
    for title, _, _, seconds, caption in SLIDES:
        script.append(f"- **{t // 60}:{t % 60:02d} {title}.** {fill(caption)}")
        t += seconds
    (HERE / "video_script.md").write_text("\n".join(script) + "\n", encoding="utf-8")
    print("wrote", HERE / "video.mp4", f"({t} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    build(HERE / "slides.pptx")
    if a.video:
        video()
