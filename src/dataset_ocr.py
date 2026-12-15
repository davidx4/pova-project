import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import OCR_DIR, OCR_MAX_TARGET_LENGTH


def build_augmentation():
    """Light augmentation for training only: plates are always roughly upright and
    centered, so only small geometric changes and photometric noise are used."""
    return transforms.Compose([
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2),
        transforms.RandomAffine(degrees=3, translate=(0.03, 0.03), scale=(0.95, 1.05), shear=2),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3),
    ])


class OCRDataset(Dataset):
    def __init__(self, split, processor, augment=False, data_dir=OCR_DIR,
                 max_length=OCR_MAX_TARGET_LENGTH, limit=None):
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.max_length = max_length
        self.transform = build_augmentation() if augment else None

        with open(self.data_dir / f"{split}.csv", newline="", encoding="utf-8") as file:
            self.rows = list(csv.DictReader(file))
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image = Image.open(self.data_dir / row["image"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)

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
