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


def main():
    parser = argparse.ArgumentParser(description="Train a license plate detector")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data", default=str(DATASET_YAML))
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--device", default=str(get_device()))
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    set_seed(args.seed)

    model = load_model(args.model)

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
        fliplr=0.0,
    )
    if args.lr is not None:
        train_kwargs["lr0"] = args.lr

    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
