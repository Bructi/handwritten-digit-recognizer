"""MNIST dataset loader and image preprocessing helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

_EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ]
)

_TRAIN_TRANSFORM = transforms.Compose(
    [
        transforms.RandomAffine(degrees=8, translate=(0.06, 0.06), scale=(0.94, 1.06)),
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ]
)


def get_mnist_dataloaders(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    batch_size: int = 128,
) -> tuple[DataLoader, DataLoader, datasets.MNIST, datasets.MNIST]:
    """Download (if needed) and return MNIST train/test DataLoaders and Datasets."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    train_ds = datasets.MNIST(root=str(root), train=True, download=True, transform=_TRAIN_TRANSFORM)
    test_ds = datasets.MNIST(root=str(root), train=False, download=True, transform=_EVAL_TRANSFORM)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader, train_ds, test_ds


def preprocess_image(image_path: Path | str) -> tuple[torch.Tensor, np.ndarray]:
    """Load an image file, convert to MNIST-style 28x28 tensor, and return normalized tensor + array.

    Automatically inverts light-background images (e.g., dark ink on white paper)
    to match MNIST's white-digit-on-black-background convention.
    """
    img = Image.open(image_path).convert("L")
    arr = np.asarray(img, dtype=np.float32)

    # If the border/mean pixel intensity is bright, invert so digit is bright on dark background
    if arr.mean() > 127.0:
        img = ImageOps.invert(img)

    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    arr_28 = np.asarray(img, dtype=np.float32) / 255.0
    tensor = _EVAL_TRANSFORM(img).unsqueeze(0)  # shape: (1, 1, 28, 28)
    return tensor, arr_28
