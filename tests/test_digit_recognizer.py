"""Unit and integration tests for Handwritten Digit Recognizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.dataset import preprocess_image
from src.model import DigitCNN
from src.predict import predict_image, predict_mnist_sample


def test_digit_cnn_forward_shape():
    model = DigitCNN()
    x = torch.randn(4, 1, 28, 28)
    out = model(x)
    assert out.shape == (4, 10)


def test_preprocess_image_inverts_light_background(tmp_path: Path):
    # White background (255) with a dark vertical stroke (0) in the center
    arr = np.full((64, 64), 255, dtype=np.uint8)
    arr[12:52, 28:36] = 0
    img_path = tmp_path / "digit_one.png"
    Image.fromarray(arr, mode="L").save(img_path)

    tensor, arr_28 = preprocess_image(img_path)
    assert tensor.shape == (1, 1, 28, 28)
    assert arr_28.shape == (28, 28)
    # After inversion, center stroke should be brighter than corners
    assert arr_28[14, 14] > arr_28[0, 0]


def test_predict_mnist_sample_and_image(tmp_path: Path):
    res = predict_mnist_sample(0)
    assert res["predicted_digit"] == res["true_digit"]
    assert res["confidence"] > 0.90

    # Save a synthetic dark-background digit '1' image and run image inference
    arr = np.zeros((28, 28), dtype=np.uint8)
    arr[4:24, 13:16] = 255
    img_path = tmp_path / "one.png"
    Image.fromarray(arr, mode="L").save(img_path)

    img_res = predict_image(img_path)
    assert 0 <= img_res["predicted_digit"] <= 9
    assert len(img_res["probabilities"]) == 10
