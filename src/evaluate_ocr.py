# Evaluate a TrOCR checkpoint (fine-tuned or pretrained) on ground-truth plate crops
# from the val or test split, saving per-sample predictions and grouped metrics.
#
# Usage:
#   python evaluate_ocr.py --split test --run-name trocr-base_10ep
#   python evaluate_ocr.py --split test --run-name trocr-base-pretrained \
#       --weights microsoft/trocr-base-printed
#
# NOTE: Always pass --run-name when evaluating external --weights, otherwise outputs
#       are written to the default results/ocr/<OCR_MODEL_NAME>_seed<seed>/ folder.
# NOTE: Use --timing-only to measure model.generate() latency (saving timing_<split>.json);
#       by default it runs full evaluation and writes predictions and metrics.
#
# Outputs saved under results/ocr/<run_name>/:
#   predictions_<split>.csv, metrics_<split>.json.

import argparse
import csv
import json
import time

import torch
from torch.utils.data import DataLoader

from config import (
    DEFAULT_TRAIN_SEED,
    NUM_WORKERS,
    OCR_BATCH_SIZE,
    OCR_DIR,
    OCR_MAX_TARGET_LENGTH,
    OCR_MODEL_NAME,
    OCR_NUM_BEAMS,
    RESULTS_DIR,
)
from dataset_ocr import OCRDataset
from ocr_utils import compute_metrics, evaluate_loader, load_ocr_model


# Partition prediction rows by a metadata column (e.g. "type" or "layout")
# and compute exact match and CER for each group in sorted order.
def group_metrics(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(row[key], []).append(row)
    return {
        name: compute_metrics([r["text"] for r in items], [r["prediction"] for r in items])
        for name, items in sorted(groups.items())
    }

def measure_inference(model, loader, device, num_beams):
    model.eval()
    warmup = 10
    total_time = 0.0
    samples = 0

    with torch.inference_mode():
        for i, batch in enumerate(loader):
            pixel_values = batch["pixel_values"].to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            model.generate(
                pixel_values,
                max_length=OCR_MAX_TARGET_LENGTH,
                num_beams=num_beams,
                early_stopping=True,
            )

            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            if i >= warmup:
                total_time += elapsed
                samples += pixel_values.shape[0]

    if samples == 0:
        raise ValueError("Not enough samples after warm-up")

    return total_time * 1000 / samples, samples

# Parse CLI arguments, run batched beam-search evaluation, and write CSV/JSON reports.
def main():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned TrOCR model on ground-truth crops")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--weights", default=None, help="folder of a saved model (default: <run>/best)")
    parser.add_argument("--data-dir", default=str(OCR_DIR))
    # Only used to compose the default run_name (evaluation does not call set_seed).
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED)
    parser.add_argument("--batch-size", type=int, default=OCR_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--num-beams", type=int, default=OCR_NUM_BEAMS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    run_name = args.run_name or f"{OCR_MODEL_NAME.split('/')[-1]}_seed{args.seed}"
    run_dir = RESULTS_DIR / "ocr" / run_name
    weights = args.weights or run_dir / "best"

    processor, model = load_ocr_model(str(weights), device)

    # No augmentation during evaluation; beam search uses OCR_MAX_TARGET_LENGTH (16) and --num-beams (4).
    dataset = OCRDataset(args.split, processor, augment=False, data_dir=args.data_dir, limit=args.limit)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    if args.timing_only:
        inference_ms, samples = measure_inference(model, loader, device, args.num_beams)

        results = {
            "split": args.split,
            "weights": str(weights),
            "samples": samples,
            "batch_size": args.batch_size,
            "num_beams": args.num_beams,
            "inference_ms": inference_ms,
            "gpu": torch.cuda.get_device_name(device)
                if device.type == "cuda" else "cpu",
        }

        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / f"timing_{args.split}.json").write_text(json.dumps(results, indent=2))

        print(f"Inference time: {inference_ms:.3f} ms/image")
        return

    rows, overall = evaluate_loader(model, processor, loader, device, OCR_MAX_TARGET_LENGTH, args.num_beams)

    # Save per-sample predictions CSV with Unix line endings.
    predictions_path = run_dir / f"predictions_{args.split}.csv"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(predictions_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "type", "layout", "text", "prediction", "correct"],
                                lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "correct": int(row["text"] == row["prediction"])})

    # Save overall metrics plus vehicle-type and plate-layout breakdowns.
    results = {
        "split": args.split,
        "weights": str(weights),
        "overall": overall,
        "by_type": group_metrics(rows, "type"),
        "by_layout": group_metrics(rows, "layout"),
    }
    (run_dir / f"metrics_{args.split}.json").write_text(json.dumps(results, indent=2))

    # Print formatted summary to stdout.
    print(f"\nSplit: {args.split}   Samples: {overall['samples']}")
    print(f"Exact match: {overall['exact_match']:.4f}")
    print(f"CER:         {overall['cer']:.4f}")
    for title, key in (("Vehicle type", "by_type"), ("Plate layout", "by_layout")):
        print(f"\n{title}:")
        for name, values in results[key].items():
            print(f"  {name:12s} n={values['samples']:5d}  exact {values['exact_match']:.4f}  CER {values['cer']:.4f}")
    print(f"\nPredictions: {predictions_path}")


if __name__ == "__main__":
    main()