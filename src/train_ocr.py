# Fine-tune a TrOCR model (trocr-small-printed or trocr-base-printed) end to end
# on ground-truth license plate crops (10% margin per side).
#
# Usage examples:
#   python train_ocr.py --model-name microsoft/trocr-small-printed \
#       --run-name trocr-small_10ep --epochs 10 --batch-size 32 --lr 5e-5 --patience 3
#   python train_ocr.py --model-name microsoft/trocr-base-printed \
#       --run-name trocr-base_10ep --epochs 10 --batch-size 16 --lr 3e-5 --patience 10
#
# Training setup:
#   - All encoder and decoder weights trainable; crops resized to 384x384 by processor
#   - Target text padded to 16 tokens (padding masked with label -100)
#   - AdamW (weight decay 0.01), linear schedule with 5% warm-up, grad clipping at 1.0
#   - bf16 mixed precision (no GradScaler needed), seed 83
#   - Beam search decoding at validation (4 beams, max 16 tokens)
#
# NOTE: Checkpoint selection and early stopping here track the lowest validation CER
#       (with exact match breaking ties). The main used highest validation exact match
#       as the primary criterion (with lower CER as tie-breaker).
#
# Outputs saved under results/ocr/<run_name>/: best/, history.csv, summary.json.

import argparse
import csv
import json
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from config import (
    DEFAULT_TRAIN_SEED,
    NUM_WORKERS,
    OCR_BATCH_SIZE,
    OCR_DIR,
    OCR_EPOCHS,
    OCR_LEARNING_RATE,
    OCR_MAX_TARGET_LENGTH,
    OCR_MODEL_NAME,
    OCR_NUM_BEAMS,
    RESULTS_DIR,
)
from dataset_ocr import OCRDataset
from ocr_utils import evaluate_loader, load_ocr_model, set_seed


# Parse CLI arguments, build datasets/loaders/optimizer, and run the training loop.
def main():
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR on license plate crops")
    parser.add_argument("--model-name", default=OCR_MODEL_NAME)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--data-dir", default=str(OCR_DIR))
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED)
    parser.add_argument("--epochs", type=int, default=OCR_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=OCR_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=OCR_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--patience", type=int, default=3, help="stop after N epochs without val improvement")
    parser.add_argument("--num-beams", type=int, default=OCR_NUM_BEAMS)
    parser.add_argument("--limit", type=int, default=None, help="use only N samples per split (smoke test)")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)

    # Default run name uses the Hugging Face model short name and seed.
    short_name = args.model_name.split("/")[-1]
    run_name = args.run_name or f"{short_name}_seed{args.seed}"
    run_dir = RESULTS_DIR / "ocr" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    processor, model = load_ocr_model(args.model_name, device)

    # Apply light training augmentation only on the train split; validation is deterministic.
    train_set = OCRDataset("train", processor, augment=True, data_dir=args.data_dir, limit=args.limit)
    val_set = OCRDataset("val", processor, augment=False, data_dir=args.data_dir, limit=args.limit)
    # drop_last=True loses no samples on the full 8,000-crop train split for batch 32 or 16
    # (note: --limit smaller than batch_size would yield zero training batches).
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    print(f"Train: {len(train_set)}  Val: {len(val_set)}  Device: {device}")

    # AdamW with linear decay and 5% linear warm-up over total optimizer steps.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.05 * total_steps), num_training_steps=total_steps
    )

    # Enable bf16 mixed precision on supported CUDA GPUs (bf16 does not need GradScaler).
    use_amp = device.type == "cuda" and not args.no_amp and torch.cuda.is_bf16_supported()
    print(f"bf16 mixed precision: {use_amp}")

    # Initialize per-epoch training/validation log CSV.
    history_path = run_dir / "history.csv"
    with open(history_path, "w", newline="") as file:
        csv.writer(file).writerow(["epoch", "train_loss", "val_exact_match", "val_cer", "seconds"])

    # Track best checkpoint by (lowest CER, highest exact match).
    best = {"cer": float("inf"), "exact_match": 0.0, "epoch": 0}
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        losses = []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = model(
                    pixel_values=batch["pixel_values"].to(device),
                    labels=batch["labels"].to(device),
                ).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())

        # Evaluate on the validation split after each epoch with beam search decoding.
        _, metrics = evaluate_loader(model, processor, val_loader, device,
                                     OCR_MAX_TARGET_LENGTH, args.num_beams)
        train_loss = sum(losses) / len(losses)
        seconds = time.time() - start
        print(f"Epoch {epoch}: loss {train_loss:.4f}  val exact-match {metrics['exact_match']:.4f}  "
              f"val CER {metrics['cer']:.4f}  ({seconds:.0f}s)")

        with open(history_path, "a", newline="") as file:
            csv.writer(file).writerow([epoch, f"{train_loss:.5f}", f"{metrics['exact_match']:.5f}",
                                       f"{metrics['cer']:.5f}", f"{seconds:.0f}"])

        # Select checkpoint by highest validation exact match; lowest validation CER breaks ties.
        improved = (metrics["exact_match"], -metrics["cer"]) > (best["exact_match"], -best["cer"])
        if improved:
            best = {"cer": metrics["cer"], "exact_match": metrics["exact_match"], "epoch": epoch}
            epochs_without_improvement = 0
            model.save_pretrained(run_dir / "best")
            processor.save_pretrained(run_dir / "best")
            print("  saved new best model")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"No improvement for {args.patience} epochs, stopping.")
                break

    # Save run metadata, CLI args, best validation metrics, and GPU name (queries device 0).
    summary = {"run_name": run_name, "args": vars(args), "best": best,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nBest epoch {best['epoch']}: val exact-match {best['exact_match']:.4f}, val CER {best['cer']:.4f}")
    print(f"Saved in {run_dir}")


if __name__ == "__main__":
    main()