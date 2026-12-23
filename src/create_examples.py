"""Export eight RodoSol-ALPR test examples."""

import argparse
import csv
import random
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageStat

from config import BASE_DIR, DATASET_ZIP, DEFAULT_TRAIN_SEED, OCR_CROP_PADDING
from preprocess import CSV_COLUMNS, convert_annotation, get_bbox, parse_annotation
from preprocess_ocr import crop_plate


def select_examples(archive, seed):
    """Choose a darker and a brighter scene for each type and layout."""
    split = next(p for p in archive.namelist() if Path(p).name == "split.txt")
    root = Path(split).parent
    paths = []
    for line in archive.read(split).decode("utf-8-sig").splitlines():
        if line.strip():
            source, subset = line.strip().split(";")
            if subset == "testing":
                paths.append(Path(source))

    random.Random(seed).shuffle(paths)
    groups = {(t, l): [] for t in ("car", "motorcycle")
              for l in ("Brazilian", "Mercosur")}
    for source in paths:
        path = root / source
        raw = archive.read(path.with_suffix(".txt").as_posix())
        fields, _ = parse_annotation(raw.decode())
        group = groups[fields["type"].lower(), fields["layout"]]
        if len(group) >= 24:
            continue
        with Image.open(BytesIO(archive.read(path.as_posix()))) as image:
            image.thumbnail((128, 72))
            brightness = ImageStat.Stat(image.convert("L")).mean[0]
        group.append((brightness, source))
        if all(len(g) == 24 for g in groups.values()):
            break

    for key, group in groups.items():
        if len(group) < 2:
            raise ValueError(f"Too few test examples for {key}")
        group.sort()
        # Avoid the most extreme exposures when enough candidates are available.
        offset = len(group) // 8
        for _, source in (group[offset], group[-1 - offset]):
            yield root, source


def export_example(archive, root, source, out):
    path = root / source
    name = f"{source.parent.name}_{source.stem}"
    raw = archive.read(path.with_suffix(".txt").as_posix())
    fields, corners = parse_annotation(raw.decode())
    image_path = Path("images") / f"{name}.jpg"
    (out / image_path).write_bytes(archive.read(path.as_posix()))
    (out / "annotations" / f"{name}.txt").write_bytes(raw)

    with Image.open(out / image_path) as image:
        width, height = image.size
        box = get_bbox(corners, width, height)
        crop = crop_plate(image.convert("RGB"), box, OCR_CROP_PADDING)
        crop.save(out / "crops" / f"{name}.jpg", quality=95)

    label = convert_annotation(box, width, height)
    (out / "labels" / f"{name}.txt").write_text(label, encoding="utf-8")
    return {
        "split": "test", "name": name, "image": image_path.as_posix(),
        "source": source.as_posix(), "type": fields["type"],
        "layout": fields["layout"], "plate": fields["plate"],
        "x_min": box[0], "y_min": box[1], "x_max": box[2], "y_max": box[3],
        "width": width, "height": height, "corners": fields["corners"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DATASET_ZIP)
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED)
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "examples")
    args = parser.parse_args()
    out = args.output_dir
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"{out} is not empty. Choose another --output-dir.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "examples"
        for folder in ("images", "annotations", "labels", "crops"):
            (stage / folder).mkdir(parents=True)
        with ZipFile(args.zip) as archive:
            rows = [export_example(archive, root, source, stage)
                    for root, source in select_examples(archive, args.seed)]
        if len({r["name"] for r in rows}) != 8:
            raise ValueError("Expected eight unique examples.")
        with (stage / "annotations.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        stage.rename(out)
    print(f"Created {len(rows)} examples in {out}")


if __name__ == "__main__":
    main()
