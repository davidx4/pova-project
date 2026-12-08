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

SPLIT_MAP = {
    "training": "train",
    "validation": "val",
    "testing": "test",
}


IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720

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


def get_bbox(corners, width, height):
    xs, ys = zip(*corners)

    x_min = max(0, min(xs))
    y_min = max(0, min(ys))
    x_max = min(width, max(xs))
    y_max = min(height, max(ys))

    if x_min >= x_max or y_min >= y_max:
        raise ValueError(f"Invalid bounding box: {corners}")

    return x_min, y_min, x_max, y_max


def convert_annotation(bbox, width, height):
    x_min, y_min, x_max, y_max = bbox

    x_center = (x_min + x_max) / (2 * width)
    y_center = (y_min + y_max) / (2 * height)
    box_width = (x_max - x_min) / width
    box_height = (y_max - y_min) / height

    return (f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}\n")


def create_dataset_yaml():
    data = {
        "path": str(DETECTION_DIR),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(CLASSES)),
    }

    DATASET_YAML.write_text(yaml.safe_dump(data, sort_keys=False))


def preprocess(zip_path, annotations_only=False):
    DETECTION_DIR.mkdir(parents=True, exist_ok=True)

    if not annotations_only:
        for split in SPLITS:
            (DETECTION_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
            (DETECTION_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = dict.fromkeys(SPLITS, 0)
    rows = []

    with ZipFile(zip_path) as archive:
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

            name = f"{image_path.parent.name}_{image_path.stem}"

            annotation = archive.read(annotation_path.as_posix()).decode()

            fields, corners = parse_annotation(annotation)
            bbox = get_bbox(corners, IMAGE_WIDTH, IMAGE_HEIGHT)

            if not annotations_only:
                image = archive.read(image_path.as_posix())
                label = convert_annotation(bbox, IMAGE_WIDTH, IMAGE_HEIGHT)

                image_output = (DETECTION_DIR / "images" / split / f"{name}.jpg")
                label_output = (DETECTION_DIR / "labels" / split / f"{name}.txt")

                image_output.write_bytes(image)
                label_output.write_text(label)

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

    with open(ANNOTATIONS_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    if not annotations_only:
        create_dataset_yaml()

    print("\nDataset prepared:")
    for split, count in counts.items():
        print(f"  {split}: {count}")

    print(f"  Total: {sum(counts.values())}")
    if not annotations_only:
        print(f"\nDataset YAML: {DATASET_YAML}")
    print(f"Annotations CSV: {ANNOTATIONS_CSV}")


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