# Prepare the RodoSol-ALPR dataset for single-class license plate detection.
# Reads images and annotations directly from the zip archive (without extracting
# it first), writes YOLO-format images/labels and a local dataset.yaml, and
# exports metadata for all samples to annotations.csv (used downstream for OCR
# cropping and error analysis).
#
# Usage:
#   python preprocess.py
#   python preprocess.py --zip /path/to/RodoSol-ALPR.zip
#   python preprocess.py --annotations-only

import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import yaml
from tqdm import tqdm

from config import (
    ANNOTATIONS_CSV,
    DATASET_ZIP,
    DETECTION_DIR,
    DATASET_YAML,
    SPLITS,
    CLASSES,
)

# Maps subset names from RodoSol-ALPR's split.txt to project directory names.
SPLIT_MAP = {
    "training": "train",
    "validation": "val",
    "testing": "test",
}


# Fixed image resolution of the RodoSol-ALPR dataset (pixels).
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720

# Schema for annotations.csv, storing both detection bboxes and plate metadata.
CSV_COLUMNS = [
    "split",
    "name",
    "image",
    "source",
    "type",
    "layout",
    "plate",
    "x_min",
    "y_min",
    "x_max",
    "y_max",
    "width",
    "height",
    "corners",
]


# Parse a key-value annotation .txt file and return (fields_dict, corner_points).
def parse_annotation(annotation):
    fields = dict(
        line.split(": ", 1)
        for line in annotation.strip().splitlines()
    )

    corners = [
        tuple(map(int, point.split(",")))
        for point in fields["corners"].split()
    ]

    return fields, corners


# Convert the 4 plate corners into a tight axis-aligned bounding box clamped to
# image bounds; raise ValueError if the resulting box is degenerate.
def get_bbox(corners, width, height):
    xs, ys = zip(*corners)

    x_min = max(0, min(xs))
    y_min = max(0, min(ys))
    x_max = min(width, max(xs))
    y_max = min(height, max(ys))

    if x_min >= x_max or y_min >= y_max:
        raise ValueError(f"Invalid bounding box: {corners}")

    return x_min, y_min, x_max, y_max


# Convert pixel coordinates (x_min, y_min, x_max, y_max) into a normalized
# single-class (class 0) YOLO label line: "0 x_center y_center width height".
def convert_annotation(bbox, width, height):
    x_min, y_min, x_max, y_max = bbox

    x_center = (x_min + x_max) / (2 * width)
    y_center = (y_min + y_max) / (2 * height)
    box_width = (x_max - x_min) / width
    box_height = (y_max - y_min) / height

    return (f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}\n")


# Write the local Ultralytics dataset.yaml pointing to DETECTION_DIR.
# (Cluster batch jobs regenerate a separate dataset.yaml in local scratch.)
def create_dataset_yaml():
    data = {
        "path": str(DETECTION_DIR),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(CLASSES)),
    }

    DATASET_YAML.write_text(yaml.safe_dump(data, sort_keys=False))


# Extract dataset entries from the zip archive and write detection files and/or
# annotations.csv depending on annotations_only.
def preprocess(zip_path, annotations_only=False):
    DETECTION_DIR.mkdir(parents=True, exist_ok=True)

    # Create image/label split folders only when writing detection files.
    if not annotations_only:
        for split in SPLITS:
            (DETECTION_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
            (DETECTION_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = dict.fromkeys(SPLITS, 0)
    rows = []

    with ZipFile(zip_path) as archive:
        # Locate split.txt inside the archive and treat its folder as root.
        split_file = next(
            name for name in archive.namelist()
            if name.endswith("/split.txt")
        )

        root = Path(split_file).parent
        entries = archive.read(split_file).decode().splitlines()

        for entry in tqdm(entries, desc="Preprocessing"):
            if not entry.strip():
                continue

            relative_path, subset = entry.strip().split(";")
            split = SPLIT_MAP[subset]

            image_path = root / relative_path
            annotation_path = image_path.with_suffix(".txt")

            # Prefix with the parent folder name to avoid collisions across subdirectories.
            name = f"{image_path.parent.name}_{image_path.stem}"

            # Read raw annotation using POSIX path (required by zipfile) and compute bbox.
            annotation = archive.read(annotation_path.as_posix()).decode()

            fields, corners = parse_annotation(annotation)
            bbox = get_bbox(corners, IMAGE_WIDTH, IMAGE_HEIGHT)

            # Copy image bytes and write normalized YOLO label unless running metadata-only.
            if not annotations_only:
                image = archive.read(image_path.as_posix())
                label = convert_annotation(bbox, IMAGE_WIDTH, IMAGE_HEIGHT)

                image_output = (DETECTION_DIR / "images" / split / f"{name}.jpg")
                label_output = (DETECTION_DIR / "labels" / split / f"{name}.txt")

                image_output.write_bytes(image)
                label_output.write_text(label)

            # Collect full sample metadata (including raw corner coordinates).
            rows.append({
                "split": split,
                "name": name,
                "image": f"images/{split}/{name}.jpg",
                "source": Path(relative_path).as_posix(),
                "type": fields.get("type", ""),
                "layout": fields.get("layout", ""),
                "plate": fields.get("plate", ""),
                "x_min": bbox[0],
                "y_min": bbox[1],
                "x_max": bbox[2],
                "y_max": bbox[3],
                "width": IMAGE_WIDTH,
                "height": IMAGE_HEIGHT,
                "corners": fields["corners"],
            })

            counts[split] += 1

    # Write annotations.csv with consistent Unix line endings.
    with open(ANNOTATIONS_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    if not annotations_only:
        create_dataset_yaml()

    # Print summary counts per split and output file locations.
    print("\nDataset prepared:")
    for split, count in counts.items():
        print(f"  {split}: {count}")

    print(f"  Total: {sum(counts.values())}")
    if not annotations_only:
        print(f"\nDataset YAML: {DATASET_YAML}")
    print(f"Annotations CSV: {ANNOTATIONS_CSV}")


# Parse CLI arguments and run preprocessing.
def main():
    parser = argparse.ArgumentParser(description="Prepare RodoSol-ALPR for license plate detection")
    parser.add_argument("--zip", type=Path, default=DATASET_ZIP)
    parser.add_argument(
        "--annotations-only",
        action="store_true",
        help="Only (re)create annotations.csv; do not write images, labels or dataset.yaml",
    )
    args = parser.parse_args()

    preprocess(args.zip, annotations_only=args.annotations_only)


if __name__ == "__main__":
    main()