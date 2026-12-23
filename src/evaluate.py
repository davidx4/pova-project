import argparse
import json
from pathlib import Path

from config import (
    DATASET_YAML,
    RESULTS_DIR,
    MODELS,
    DEFAULT_TRAIN_SEED,
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
)
from utils import get_device, load_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate a license plate detector")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--device", default=str(get_device()))
    parser.add_argument("--weights", default=None)
    parser.add_argument("--data", default=str(DATASET_YAML))
    args = parser.parse_args()

    run_name = f"{args.model}_{args.imgsz}_seed{args.seed}"
    run_dir = RESULTS_DIR / "detection" / run_name

    weights = Path(args.weights) if args.weights else run_dir / "weights" / "best.pt"
    weights = weights.resolve()

    if weights.parent.name == "weights":
        run_dir = weights.parent.parent

    model = load_model(args.model, weights)

    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch_size,
        workers=args.workers,
        device=args.device,
        project=str(run_dir),
        name=f"eval_{args.split}",
        exist_ok=True,
        plots=True,
    )

    results = {
        "model": args.model,
        "weights": str(weights),
        "split": args.split,
        "imgsz": args.imgsz,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "batch_size": args.batch_size,
        "inference_ms": float(metrics.speed["inference"]),
        "detector_ms": float(sum(
            metrics.speed[key]
            for key in ("preprocess", "inference", "postprocess")
        )),
    }

    output = run_dir / f"eval_{args.split}" / "metrics.json"
    output.write_text(json.dumps(results, indent=2))

    print(f"\nModel: {args.model}")
    print(f"Split: {args.split}")
    print(f"Precision:    {metrics.box.mp:.4f}")
    print(f"Recall:       {metrics.box.mr:.4f}")
    print(f"mAP@0.5:      {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()