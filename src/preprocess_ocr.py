import argparse
import csv
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from config import (
    ANNOTATIONS_CSV,
    DETECTION_DIR,
    OCR_CROP_PADDING,
    OCR_DIR,
    SPLITS,
)

CSV_COLUMNS = ["image", "text", "layout", "type", "width", "height"]


def padded_box(box, padding, image_width, image_height):
    """Enlarge a box (x_min, y_min, x_max, y_max) by `padding` (fraction of its
    width/height, per side) and clamp it to the image. Returns integer coordinates.

    The same function should be used to crop plates from predicted boxes in
    evaluate_pipeline.py, so that ground-truth and predicted crops are consistent.
    """
    x_min, y_min, x_max, y_max = box
    pad_x = (x_max - x_min) * padding
    pad_y = (y_max - y_min) * padding

    return (
        max(0, int(round(x_min - pad_x))),
        max(0, int(round(y_min - pad_y))),
        min(image_width, int(round(x_max + pad_x))),
        min(image_height, int(round(y_max + pad_y))),
    )


def crop_plate(image, box, padding):
    return image.crop(padded_box(box, padding, image.width, image.height))


def preprocess_ocr(padding, limit=None, quality=95):
    with open(ANNOTATIONS_CSV, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if limit:
        rows = rows[:limit]

    for split in SPLITS:
        (OCR_DIR / "images" / split).mkdir(parents=True, exist_ok=True)

    labels = {split: [] for split in SPLITS}
    lengths = Counter()
    chars = Counter()

    for row in tqdm(rows, desc="Cropping plates"):
        split = row["split"]
        box = tuple(int(row[key]) for key in ("x_min", "y_min", "x_max", "y_max"))

        with Image.open(DETECTION_DIR / row["image"]) as image:
            crop = crop_plate(image.convert("RGB"), box, padding)

        relative_path = f"images/{split}/{row['name']}.jpg"
        crop.save(OCR_DIR / relative_path, quality=quality)

        text = row["plate"]
        lengths[len(text)] += 1
        chars.update(text)

        labels[split].append({
            "image": relative_path,
            "text": text,
            "layout": row["layout"],
            "type": row["type"],
            "width": crop.width,
            "height": crop.height,
        })

    for split in SPLITS:
        with open(OCR_DIR / f"{split}.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(labels[split])

    print("\nOCR dataset prepared:")
    for split in SPLITS:
        print(f"  {split}: {len(labels[split])}")
    print(f"  Total: {sum(len(v) for v in labels.values())}")
    print(f"\nCrop padding: {padding}")
    print(f"Text lengths: {dict(sorted(lengths.items()))}")
    print(f"Characters ({len(chars)}): {''.join(sorted(chars))}")
    print(f"\nOutput folder: {OCR_DIR}")


def main():
    parser = argparse.ArgumentParser(description="Create the OCR dataset (plate crops + text)")
    parser.add_argument("--padding", type=float, default=OCR_CROP_PADDING)
    parser.add_argument("--limit", type=int, default=None, help="only the first N annotations (quick test)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality")
    args = parser.parse_args()

    preprocess_ocr(args.padding, args.limit, args.quality)


if __name__ == "__main__":
    main()
