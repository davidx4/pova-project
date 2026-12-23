"""
Compare YOLO11 and RT-DETR pipeline predictions and visualize recognition errors.

Reads predictions_test.csv from both pipelines and loads images from the
preprocessed dataset or the original ZIP archive. Displays ground-truth
text, predicted plate crops and OCR predictions side by side.

Outputs:
    doc/figures/pipeline_errors.pdf          - Selected error examples.
    results/pipeline/error_analysis/         - All error cases (CSV) and PDF previews.

Usage (from the project root):
    # Generate previews and automatically select representative errors
    python src/plot_errors.py

    # Select specific examples using image names from error_cases.csv
    python src/plot_errors.py --images cars-br_img_000123 cars-me_img_000456
"""

import argparse
import csv
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import BASE_DIR, DATASET_ZIP, DETECTION_DIR, RESULTS_DIR, OCR_CROP_PADDING

PIPE = RESULTS_DIR / "pipeline"
OCR = "trocr-base-printed_seed83"
OUT = BASE_DIR / "doc" / "figures"


def read_run(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    index = {r["image"]: r for r in rows}
    if not rows or len(index) != len(rows):
        raise ValueError(f"Empty file or duplicate image names: {path}")
    return index


def category(y, r):
    if y["outcome"] == "no_detection":
        return "YOLO missed"
    if r["outcome"] == "no_detection":
        return "RT-DETR missed"
    if y["correct"] == r["correct"] == "0":
        return "Both wrong"
    return "YOLO wrong" if y["correct"] == "0" else "RT-DETR wrong"


def load_image(key, archive, members):
    if archive is None:
        with Image.open(DETECTION_DIR / key) as image:
            return image.convert("RGB")
    with archive.open(members[Path(key).name]) as file, Image.open(file) as image:
        return image.convert("RGB")


def draw(ax, image, row, padding):
    ax.set_axis_off()
    if row["outcome"] == "no_detection":
        ax.text(.5, .5, "No detection", ha="center", va="center", color="#a32929")
        return
    x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
    dx, dy = (x2-x1)*padding, (y2-y1)*padding
    box = (max(0, round(x1-dx)), max(0, round(y1-dy)),
           min(image.width, round(x2+dx)), min(image.height, round(y2+dy)))
    ax.imshow(image.crop(box), interpolation="nearest")
    ax.text(.5, -.08, row["prediction"] or "(empty)", transform=ax.transAxes,
            va="top", ha="center", fontfamily="monospace", parse_math=False,
            color="#18633b" if row["correct"] == "1" else "#a32929")


def render(keys, yolo, rt, output, archive, members, padding, numbered=False):
    fig, axes = plt.subplots(len(keys), 2, figsize=(6.2, 1.33*len(keys)+.42), squeeze=False)
    fig.subplots_adjust(left=.30, right=.99, top=1-.32/fig.get_figheight(),
                        bottom=.26/fig.get_figheight(), hspace=.55)
    for x, name in zip((.15, .457, .833), ("Ground truth", "YOLO11m + TrOCR", "RT-DETR-X + TrOCR")):
        fig.text(x, 1-.14/fig.get_figheight(), name, ha="center", va="center", weight="bold", fontsize=10)
    for pair, key in zip(axes, keys):
        image = load_image(key, archive, members)
        y, r = yolo[key], rt[key]
        pos = pair[0].get_position()
        label = y["text"]
        if numbered:
            label = Path(key).stem + "\n" + label
        fig.text(.15, (pos.y0+pos.y1)/2, label, ha="center", va="center",
                 fontfamily="monospace", fontsize=7 if numbered else 11)
        draw(pair[0], image, y, padding)
        draw(pair[1], image, r, padding)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo", type=Path, default=PIPE / f"yolo11m-960+{OCR}/predictions_test.csv")
    parser.add_argument("--rtdetr", type=Path, default=PIPE / f"rtdetr-x-960+{OCR}/predictions_test.csv")
    parser.add_argument("--images", nargs="+", help="Selected image stems from error_cases.csv")
    parser.add_argument("--padding", type=float, default=OCR_CROP_PADDING)
    args = parser.parse_args()
    y, r = read_run(args.yolo), read_run(args.rtdetr)
    if y.keys() != r.keys() or any(y[k]["text"] != r[k]["text"] for k in y):
        raise ValueError("Runs must contain the same images and ground truth.")
    counts = Counter((int(y[k]["correct"]), int(r[k]["correct"])) for k in y)
    print(f"Images: {len(y)}, both correct: {counts[1,1]}, both wrong: {counts[0,0]}")
    print(f"Only YOLO pipeline wrong: {counts[0,1]}, only RT-DETR pipeline wrong: {counts[1,0]}")
    errors = sorted((k for k in y if "0" in (y[k]["correct"], r[k]["correct"])),
                    key=lambda k: (category(y[k], r[k]), k))
    if not errors:
        print("No errors.")
        return
    folder = PIPE / "error_analysis"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "error_cases.csv").open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file)
        w.writerow(["name", "category", "text", "type", "layout", "yolo", "rtdetr",
                    "yolo_outcome", "rtdetr_outcome", "yolo_iou", "rtdetr_iou"])
        for k in errors:
            w.writerow([Path(k).stem, category(y[k], r[k]), y[k]["text"], y[k]["type"],
                        y[k]["layout"], y[k]["prediction"], r[k]["prediction"],
                        y[k]["outcome"], r[k]["outcome"], y[k]["iou"], r[k]["iou"]])
    print(folder / "error_cases.csv")
    if args.images:
        lookup = {Path(k).stem: k for k in errors}
        selected = [lookup[Path(name).stem] for name in args.images]
    else:
        selected = []
        for group in ("YOLO missed", "RT-DETR missed", "YOLO wrong", "RT-DETR wrong", "Both wrong"):
            matches = [k for k in errors if category(y[k], r[k]) == group]
            if matches:
                selected.append(matches[0])
    archive, members = None, {}
    if not all((DETECTION_DIR / k).is_file() for k in errors):
        archive = ZipFile(DATASET_ZIP)
        members = {f"{Path(p).parent.name}_{Path(p).name}": p
                   for p in archive.namelist() if p.lower().endswith(".jpg")}
    try:
        render(selected, y, r, OUT / "pipeline_errors.pdf", archive, members, args.padding)
        if not args.images:
            for i in range(0, len(errors), 8):
                render(errors[i:i+8], y, r, folder / f"preview_{i//8+1:02}.pdf",
                       archive, members, args.padding, numbered=True)
    finally:
        if archive:
            archive.close()


if __name__ == "__main__":
    main()
