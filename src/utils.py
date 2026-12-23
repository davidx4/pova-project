import random

import numpy as np
import torch
from ultralytics import YOLO, RTDETR

# Default device selection function.
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# Set random seed for reproducibility.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_model(model_type, weights=None):
    weights = str(weights) if weights else f"{model_type}.pt"
    if model_type.startswith("rtdetr"):
        return RTDETR(weights)
    return YOLO(weights)