# Shared OCR utilities for TrOCR training, evaluation, and end-to-end inference.
# Heavy dependencies (torch, transformers) are imported lazily inside functions
# so text normalization and metrics can be used without loading the full ML stack.

import random

import numpy as np


# Seed Python, NumPy, and PyTorch CPU/CUDA RNGs for OCR runs (no cuDNN deterministic flag).
def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Standardize plate strings identically across runs:
# strip spaces, trim outer whitespace, and convert to uppercase.
def normalize_text(text):
    return text.replace(" ", "").strip().upper()


# Compute character-level Levenshtein distance using two-row dynamic programming.
def edit_distance(a, b):
    """Levenshtein distance between two strings."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (char_a != char_b),
            ))
        previous = current
    return previous[-1]


# Compute corpus-level exact match and CER after normalizing both references and predictions.
# Because CER divides total edits by total reference characters, insertions can push it > 100%.
def compute_metrics(references, predictions):
    """Exact-match accuracy and Character Error Rate (CER).

    CER = total edit distance / total number of reference characters (corpus level).
    """
    references = [normalize_text(r) for r in references]
    predictions = [normalize_text(p) for p in predictions]

    exact = sum(r == p for r, p in zip(references, predictions))
    edits = sum(edit_distance(r, p) for r, p in zip(references, predictions))
    chars = sum(len(r) for r in references)

    return {
        "samples": len(references),
        "exact_match": exact / len(references) if references else 0.0,
        "cer": edits / chars if chars else 0.0,
    }


# Load a TrOCR processor/model from a Hugging Face checkpoint or local saved directory,
# and sync special token IDs required for generation (both config and generation_config).
def load_ocr_model(name_or_path, device):
    """Load a TrOCR processor and model (pretrained name or a saved folder)."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(name_or_path)
    model = VisionEncoderDecoderModel.from_pretrained(name_or_path)

    tokenizer = processor.tokenizer
    # Set BOS/PAD/EOS tokens consistently to avoid decoding errors during model.generate().
    for config in (model.config, model.generation_config):
        config.decoder_start_token_id = tokenizer.cls_token_id
        config.pad_token_id = tokenizer.pad_token_id
        config.eos_token_id = tokenizer.sep_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    return processor, model.to(device)


# Decode a batch of preprocessed pixel_values with beam search and normalize outputs.
def generate_texts(model, processor, pixel_values, device, max_length, num_beams):
    import torch

    with torch.no_grad():
        ids = model.generate(
            pixel_values.to(device),
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
        )
    return [normalize_text(t) for t in processor.batch_decode(ids, skip_special_tokens=True)]


# Convenience wrapper to preprocess PIL plate crops and run generate_texts.
def predict_images(model, processor, images, device, max_length, num_beams):
    """Read the text of a list of PIL plate crops (used by the full pipeline)."""
    pixel_values = processor(images=images, return_tensors="pt").pixel_values
    return generate_texts(model, processor, pixel_values, device, max_length, num_beams)


# Run inference over an entire DataLoader in eval mode, returning per-sample rows and metrics.
def evaluate_loader(model, processor, loader, device, max_length, num_beams):
    """Run the model on a DataLoader. Returns (rows, metrics)."""
    model.eval()
    rows = []

    for batch in loader:
        predictions = generate_texts(model, processor, batch["pixel_values"], device, max_length, num_beams)
        for i, prediction in enumerate(predictions):
            rows.append({
                "image": batch["image"][i],
                "type": batch["type"][i],
                "layout": batch["layout"][i],
                "text": batch["text"][i],
                "prediction": prediction,
            })

    metrics = compute_metrics([r["text"] for r in rows], [r["prediction"] for r in rows])
    return rows, metrics