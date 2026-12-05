import argparse
from pathlib import Path
from zipfile import ZipFile

import yaml
from tqdm import tqdm

from config import (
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


def convert_annotation(annotation, width, height):
    fields = dict(
        line.split(": ", 1)
        for line in annotation.strip().splitlines()
    )

    corners = [
        tuple(map(int, point.split(",")))
        for point in fields["corners"].split()
    ]

    xs, ys = zip(*corners)

    x_min = max(0, min(xs))
    y_min = max(0, min(ys))
    x_max = min(width, max(xs))
    y_max = min(height, max(ys))

    if x_min >= x_max or y_min >= y_max:
        raise ValueError(f"Invalid bounding box: {corners}")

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


def preprocess(zip_path):
    for split in SPLITS:
        (DETECTION_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DETECTION_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = dict.fromkeys(SPLITS, 0)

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

            image = archive.read(image_path.as_posix())
            annotation = archive.read(annotation_path.as_posix()).decode()

            label = convert_annotation(annotation, 1280, 720)

            image_output = (DETECTION_DIR / "images" / split / f"{name}.jpg")
            label_output = (DETECTION_DIR / "labels" / split / f"{name}.txt")

            image_output.write_bytes(image)
            label_output.write_text(label)

            counts[split] += 1

    create_dataset_yaml()

    print("\nDataset prepared:")
    for split, count in counts.items():
        print(f"  {split}: {count}")

    print(f"  Total: {sum(counts.values())}")
    print(f"\nDataset YAML: {DATASET_YAML}")


def main():
    parser = argparse.ArgumentParser(description="Prepare RodoSol-ALPR for license plate detection")
    parser.add_argument("--zip", type=Path, default=DATASET_ZIP)
    args = parser.parse_args()

    preprocess(args.zip)


if __name__ == "__main__":
    main()