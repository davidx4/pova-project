import argparse
import csv
import json
import time
from pathlib import Path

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

    short_name = args.model_name.split("/")[-1]
    run_name = args.run_name or f"{short_name}_seed{args.seed}"
    run_dir = RESULTS_DIR / "ocr" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    processor, model = load_ocr_model(args.model_name, device)

    train_set = OCRDataset("train", processor, augment=True, data_dir=args.data_dir, limit=args.limit)
    val_set = OCRDataset("val", processor, augment=False, data_dir=args.data_dir, limit=args.limit)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    print(f"Train: {len(train_set)}  Val: {len(val_set)}  Device: {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.05 * total_steps), num_training_steps=total_steps
    )

    use_amp = device.type == "cuda" and not args.no_amp and torch.cuda.is_bf16_supported()
    print(f"bf16 mixed precision: {use_amp}")

    history_path = run_dir / "history.csv"
    with open(history_path, "w", newline="") as file:
        csv.writer(file).writerow(["epoch", "train_loss", "val_exact_match", "val_cer", "seconds"])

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

        _, metrics = evaluate_loader(model, processor, val_loader, device,
                                     OCR_MAX_TARGET_LENGTH, args.num_beams)
        train_loss = sum(losses) / len(losses)
        seconds = time.time() - start
        print(f"Epoch {epoch}: loss {train_loss:.4f}  val exact-match {metrics['exact_match']:.4f}  "
              f"val CER {metrics['cer']:.4f}  ({seconds:.0f}s)")

        with open(history_path, "a", newline="") as file:
            csv.writer(file).writerow([epoch, f"{train_loss:.5f}", f"{metrics['exact_match']:.5f}",
                                       f"{metrics['cer']:.5f}", f"{seconds:.0f}"])

        #improved = (metrics["cer"], -metrics["exact_match"]) < (best["cer"], -best["exact_match"])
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

    summary = {"run_name": run_name, "args": vars(args), "best": best,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nBest epoch {best['epoch']}: val exact-match {best['exact_match']:.4f}, val CER {best['cer']:.4f}")
    print(f"Saved in {run_dir}")


if __name__ == "__main__":
    main()
