# PyTorch Dataset and training augmentations for cropped license plate images.
# Expects <data_dir>/<split>.csv (written by preprocess_ocr.py) with columns:
# image, text, layout, type (plus width, height).

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import OCR_DIR, OCR_MAX_TARGET_LENGTH


# Build the light photometric/geometric augmentation pipeline used during training
# color jitter, small affine warp, and Gaussian blur with p=0.3.
def build_augmentation():
    """Light augmentation for training only: plates are always roughly upright and
    centered, so only small geometric changes and photometric noise are used."""
    return transforms.Compose([
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2),
        transforms.RandomAffine(degrees=3, translate=(0.03, 0.03), scale=(0.95, 1.05), shear=2),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3),
    ])


# Loads plate crops and tokenizes target text for TrOCR fine-tuning or evaluation.
# Each sample dict contains: pixel_values, labels, text, image, type, layout.
class OCRDataset(Dataset):
    def __init__(self, split, processor, augment=False, data_dir=OCR_DIR,
                 max_length=OCR_MAX_TARGET_LENGTH, limit=None):
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.max_length = max_length
        self.transform = build_augmentation() if augment else None

        with open(self.data_dir / f"{split}.csv", newline="", encoding="utf-8") as file:
            self.rows = list(csv.DictReader(file))
        # Optional cap for quick smoke tests (note: limit=0 is treated as no limit).
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        # Open crop as RGB and apply training augmentations when enabled.
        image = Image.open(self.data_dir / row["image"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        # TrOCRProcessor resizes each crop to 384x384 pixels and normalizes it.
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)

        # Tokenize target plate string and pad/truncate to max_length (16 tokens).
        tokenizer = self.processor.tokenizer
        label_ids = tokenizer(
            row["text"],
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
        ).input_ids
        # padding positions are ignored by the loss
        labels = torch.tensor([i if i != tokenizer.pad_token_id else -100 for i in label_ids])

        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "text": row["text"],
            "image": row["image"],
            "type": row["type"],
            "layout": row["layout"],
        }