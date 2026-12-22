# Train a single-class license plate detector (YOLO11s/m or RT-DETR-L/X) via Ultralytics.
#
# Usage examples:
#   python train.py --model rtdetr-l --epochs 50 --batch-size 16 --imgsz 640 \
#       --patience 20 --optimizer AdamW --lr 0.0001
#
# Final detector setup:
#   - COCO-pretrained checkpoints, single class (license_plate)
#   - 50 epochs, patience 20, batch size 16 (effective batch 64 via Ultralytics nbs=64)
#   - AdamW, initial LR 1e-4, linear decay to 1e-6, 3-epoch warm-up, weight decay 5e-4
#   - Mixed precision (AMP), seed 83, deterministic mode, input size 640 or 960 px
#   - Ultralytics default augmentations (mosaic disabled in the last 10 epochs,
#     HSV color jitter, 10% translation, +/-50% scaling), except fliplr=0.0
#
# NOTE: Hyperparameters not explicitly passed below (nbs=64, LR decay, warm-up,
#       weight decay, and standard augmentations) rely on Ultralytics defaults.
# NOTE: When passing an explicit --optimizer (e.g. AdamW), always pass --lr too;
#       otherwise Ultralytics falls back to its default lr0=0.01 (see job_train.sh).
#       In the report's preliminary experiments, LR=2e-3 gave no improvement for
#       YOLO11 and caused NaN losses (aborting at epoch 11) for RT-DETR-L at 640 px.
#
# Outputs are saved under results/detection/<model>_<imgsz>_seed<seed>.

import argparse

from config import (
    DATASET_YAML,
    RESULTS_DIR,
    MODELS,
    DEFAULT_TRAIN_SEED,
    IMAGE_SIZE,
    BATCH_SIZE,
    MAX_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    NUM_WORKERS,
)
from utils import get_device, set_seed, load_model


# Parse CLI arguments, fix reproducibility settings, and launch Ultralytics training.
def main():
    parser = argparse.ArgumentParser(description="Train a license plate detector")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data", default=str(DATASET_YAML))
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    # Defaults to BATCH_SIZE (8) in config.py; final report runs passed --batch-size 16.
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    # Defaults to 640 px in config.py; final report runs evaluate 640 and 960 px.
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    # Calls get_device() at parser creation time, even if --device is passed explicitly.
    parser.add_argument("--device", default=str(get_device()))
    # Use --optimizer AdamW together with --lr 0.0001 to match the final report runs.
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--lr", type=float, default=None)
    # Mixed precision enabled by default; pass --no-amp to disable (matches report setup).
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    # Set random seeds prior to training (in addition to Ultralytics' seed/deterministic flags).
    set_seed(args.seed)

    # Load the chosen Ultralytics detector architecture (COCO-pretrained with pretrained=True).
    model = load_model(args.model)

    # Training arguments forwarded to Ultralytics.
    # Run names omit optimizer/LR, so extra trials (e.g. LR=2e-3) are not distinguished by name alone.
    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.imgsz,
        patience=args.patience,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        project=str(RESULTS_DIR / "detection"),
        name=f"{args.model}_{args.imgsz}_seed{args.seed}",
        pretrained=True,
        deterministic=True,
        optimizer=args.optimizer,
        amp=args.amp,
        # Disable horizontal flipping because license plates contain text.
        fliplr=0.0,
    )
    # Forward lr0 only when explicitly specified on the command line.
    if args.lr is not None:
        train_kwargs["lr0"] = args.lr

    # Checkpoint selection follows Ultralytics' highest validation fitness
    # (weighted sum dominated by mAP@0.50:0.95); best.pt is saved in the run folder.
    model.train(**train_kwargs)


if __name__ == "__main__":
    main()