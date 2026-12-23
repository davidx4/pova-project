"""
End-to-end ALPR evaluation: detector -> crop -> TrOCR -> compare with the ground truth.

For every image the most confident predicted box is used (each image has one plate).
The crop is made with the same margin as the OCR training crops (OCR_CROP_PADDING).
If the detector finds nothing, the predicted text is empty (counted as an error).

Each image is assigned to one outcome:
  correct       predicted text equals the ground truth
  no_detection  the detector returned no box
  bad_box       a box was found but IoU with the ground-truth box is below 0.5, text wrong
  ocr_error     the box is good (IoU >= 0.5) but the text is wrong

Usage (from src/), for example:
    python evaluate_pipeline.py --detector rtdetr-l --detector-weights <best.pt> \
        --ocr-run trocr-base_10ep --split val --limit 50          # quick test
    python evaluate_pipeline.py --detector rtdetr-l --detector-weights <best.pt> \
        --ocr-run trocr-base_10ep --split test                    # only at the very end

Timing: detector time is measured per image (batch 1: preprocess + inference + postprocess,
as reported by Ultralytics); OCR time is measured per batch of crops and divided by the
number of crops. The first images / batches are skipped as GPU warm-up.
"""
import argparse
import csv
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from config import (
    DETECTION_DIR,
    IMAGE_SIZE,
    MODELS,
    OCR_CROP_PADDING,
    OCR_MAX_TARGET_LENGTH,
    OCR_NUM_BEAMS,
    RESULTS_DIR,
)
from ocr_utils import compute_metrics, normalize_text
from preprocess_ocr import padded_box

IOU_THRESHOLD = 0.5
WARMUP_IMAGES = 10
WARMUP_BATCHES = 2


# ----------------------------------------------------------------------------------
# Pure functions (no torch needed, unit-testable)
# ----------------------------------------------------------------------------------

def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def classify_outcome(has_box, iou, correct):
    if correct:
        return "correct"
    if not has_box:
        return "no_detection"
    if iou < IOU_THRESHOLD:
        return "bad_box"
    return "ocr_error"


def group_metrics(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(row[key], []).append(row)
    return {
        name: compute_metrics([r["text"] for r in items], [r["prediction"] for r in items])
        for name, items in sorted(groups.items())
    }


def summarize(rows):
    """Metrics from a list of rows with keys text, prediction, type, layout, has_box, iou, outcome."""
    n = len(rows)
    ious = [r["iou"] for r in rows]  # 0.0 for images without a detection
    detected = [r for r in rows if r["has_box"]]
    outcomes = Counter(r["outcome"] for r in rows)

    return {
        "images": n,
        "end_to_end": compute_metrics([r["text"] for r in rows], [r["prediction"] for r in rows]),
        "detection": {
            "detection_rate": len(detected) / n if n else 0.0,
            "mean_iou_all": statistics.mean(ious) if ious else 0.0,
            "mean_iou_detected": statistics.mean([r["iou"] for r in detected]) if detected else 0.0,
            "fraction_iou_ge_0.5": sum(v >= 0.5 for v in ious) / n if n else 0.0,
            "fraction_iou_ge_0.75": sum(v >= 0.75 for v in ious) / n if n else 0.0,
        },
        "outcomes": {name: outcomes.get(name, 0) for name in
                     ("correct", "no_detection", "bad_box", "ocr_error")},
        "by_type": group_metrics(rows, "type"),
        "by_layout": group_metrics(rows, "layout"),
    }


def mean_without_warmup(values, skip):
    values = values[skip:] if len(values) > skip else values
    return (statistics.mean(values), statistics.median(values)) if values else (None, None)


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------

def load_annotations(split, limit, data_dir):
    with open(data_dir / "annotations.csv", newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["split"] == split]
    return rows[:limit] if limit else rows


def main():
    parser = argparse.ArgumentParser(description="End-to-end evaluation: detector + TrOCR")
    parser.add_argument("--detector", choices=MODELS, required=True)
    parser.add_argument("--detector-weights", required=True, help="path to the detector best.pt")
    parser.add_argument("--ocr-run", default=None, help="run name in results/ocr (uses <run>/best)")
    parser.add_argument("--ocr-weights", default=None, help="folder of a saved TrOCR model")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--label", default=None, help="name used for the output folder")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--conf", type=float, default=0.25, help="detector confidence threshold")
    parser.add_argument("--padding", type=float, default=OCR_CROP_PADDING)
    parser.add_argument("--ocr-batch-size", type=int, default=1)
    parser.add_argument("--num-beams", type=int, default=OCR_NUM_BEAMS)
    parser.add_argument("--limit", type=int, default=None, help="only the first N images (quick test)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--data-dir", type=Path, default=DETECTION_DIR)
    args = parser.parse_args()

    if not args.ocr_run and not args.ocr_weights:
        parser.error("give --ocr-run or --ocr-weights")

    # heavy imports here so the functions above can be tested without torch
    import torch
    from PIL import Image

    from ocr_utils import load_ocr_model, predict_images
    from utils import get_device, load_model

    device = torch.device(args.device or str(get_device()))
    ocr_weights = args.ocr_weights or str(RESULTS_DIR / "ocr" / args.ocr_run / "best")
    ocr_name = args.ocr_run or Path(ocr_weights).parent.name
    label = args.label or args.detector

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    detector = load_model(args.detector, args.detector_weights)
    processor, ocr_model = load_ocr_model(ocr_weights, device)
    ocr_model.eval()

    annotations = load_annotations(args.split, args.limit, args.data_dir)
    paths = [args.data_dir / r["image"] for r in annotations]
    print(f"{len(paths)} images ({args.split}), detector {label}, OCR {ocr_name}")

    # ---- Pass 1: detection (one image at a time) and cropping ---------------------
    # Note: the detector is called once per image with a single path. Passing a long
    # list of paths makes Ultralytics decode all the images into memory first.
    rows, crops, crop_index, det_times = [], [], [], []

    for i, ann in enumerate(annotations):
        result = detector.predict(
            source=str(paths[i]), imgsz=args.imgsz, conf=args.conf,
            max_det=10, device=str(device), verbose=False,
        )[0]
        assert Path(result.path).name == Path(ann["image"]).name, "result does not match the input"

        speed = result.speed
        det_ms = speed["preprocess"] + speed["inference"] + speed["postprocess"]
        det_times.append(det_ms)

        gt_box = tuple(float(ann[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
        row = {
            "image": ann["image"], "type": ann["type"], "layout": ann["layout"],
            "text": normalize_text(ann["plate"]), "prediction": "", "has_box": False,
            "iou": 0.0, "det_conf": "", "x1": "", "y1": "", "x2": "", "y2": "", "det_ms": round(det_ms, 3),
        }

        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            best = int(boxes.conf.argmax())
            x1, y1, x2, y2 = boxes.xyxy[best].tolist()
            row.update(has_box=True, iou=box_iou((x1, y1, x2, y2), gt_box),
                       det_conf=round(float(boxes.conf[best]), 4),
                       x1=round(x1, 2), y1=round(y1, 2), x2=round(x2, 2), y2=round(y2, 2))

            with Image.open(paths[i]) as image:
                image = image.convert("RGB")
                crops.append(image.crop(padded_box((x1, y1, x2, y2), args.padding, image.width, image.height)))
            crop_index.append(i)

        rows.append(row)
        if (i + 1) % 500 == 0:
            print(f"  detection {i + 1}/{len(paths)}", flush=True)

    # ---- Pass 2: OCR on the crops, in batches ------------------------------------
    ocr_times = []  # ms per crop, one value per batch
    for start in range(0, len(crops), args.ocr_batch_size):
        batch = crops[start:start + args.ocr_batch_size]
        sync()
        t0 = time.perf_counter()
        texts = predict_images(ocr_model, processor, batch, device, OCR_MAX_TARGET_LENGTH, args.num_beams)
        sync()
        ocr_times.append((time.perf_counter() - t0) * 1000 / len(batch))
        for j, text in enumerate(texts):
            rows[crop_index[start + j]]["prediction"] = text
        if (start // args.ocr_batch_size) % 20 == 0:
            print(f"  OCR {min(start + args.ocr_batch_size, len(crops))}/{len(crops)}", flush=True)

    for row in rows:
        row["correct"] = int(row["prediction"] == row["text"])
        row["outcome"] = classify_outcome(row["has_box"], row["iou"], bool(row["correct"]))

    # ---- Results -----------------------------------------------------------------
    summary = summarize(rows)
    det_mean, det_median = mean_without_warmup(det_times, WARMUP_IMAGES)
    ocr_mean, ocr_median = mean_without_warmup(ocr_times, WARMUP_BATCHES)
    summary["timing_ms_per_image"] = {
        "detector_mean": det_mean, "detector_median": det_median,
        "ocr_mean": ocr_mean, "ocr_median": ocr_median, "ocr_batch_size": args.ocr_batch_size,
        "total_mean": (det_mean + ocr_mean) if det_mean is not None and ocr_mean is not None else None,
    }
    summary["setup"] = {
        "detector": args.detector, "detector_weights": str(args.detector_weights),
        "ocr": ocr_name, "ocr_weights": ocr_weights, "split": args.split,
        "imgsz": args.imgsz, "conf": args.conf, "crop_padding": args.padding,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }

    ocr_metrics_path = RESULTS_DIR / "ocr" / ocr_name / f"metrics_{args.split}.json"
    if ocr_metrics_path.exists():
        summary["ocr_on_ground_truth_crops"] = json.loads(ocr_metrics_path.read_text())["overall"]

    out_dir = RESULTS_DIR / "pipeline" / f"{label}+{ocr_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["image", "type", "layout", "text", "prediction", "correct", "outcome",
              "det_conf", "iou", "x1", "y1", "x2", "y2", "det_ms"]
    with open(out_dir / f"predictions_{args.split}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "iou": round(row["iou"], 4)})
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2))

    e2e = summary["end_to_end"]
    det = summary["detection"]
    print(f"\nPipeline: {label} + {ocr_name}   split: {args.split}   images: {summary['images']}")
    print(f"End-to-end exact match: {e2e['exact_match']:.4f}   CER: {e2e['cer']:.4f}")
    print(f"Detection rate: {det['detection_rate']:.4f}   mean IoU (all): {det['mean_iou_all']:.4f}   "
          f"IoU>=0.5: {det['fraction_iou_ge_0.5']:.4f}   IoU>=0.75: {det['fraction_iou_ge_0.75']:.4f}")
    print(f"Outcomes: {summary['outcomes']}")
    for title, key in (("Vehicle type", "by_type"), ("Plate layout", "by_layout")):
        print(f"{title}:")
        for name, v in summary[key].items():
            print(f"  {name:12s} n={v['samples']:5d}  exact {v['exact_match']:.4f}  CER {v['cer']:.4f}")
    t = summary["timing_ms_per_image"]
    if t["total_mean"] is not None:
        print(f"Time per image: detector {t['detector_mean']:.1f} ms + OCR {t['ocr_mean']:.1f} ms "
              f"(batch {t['ocr_batch_size']}) = {t['total_mean']:.1f} ms  [{summary['setup']['gpu']}]")
    if "ocr_on_ground_truth_crops" in summary:
        g = summary["ocr_on_ground_truth_crops"]
        print(f"OCR alone on ground-truth crops: exact {g['exact_match']:.4f}  CER {g['cer']:.4f}")
    print(f"\nOutput: {out_dir}")


if __name__ == "__main__":
    main()
