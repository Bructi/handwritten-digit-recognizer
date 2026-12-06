"""CLI for predicting handwritten digits from image files or MNIST test samples."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision import datasets

from src.dataset import DEFAULT_DATA_DIR, _EVAL_TRANSFORM, preprocess_image
from src.model import DigitCNN

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "mnist_cnn.pt"


def load_trained_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> tuple[DigitCNN, torch.device]:
    """Load a trained DigitCNN checkpoint."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m src.train` first."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitCNN().to(device)
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, device


def predict_tensor(tensor: torch.Tensor, model: DigitCNN, device: torch.device) -> dict:
    """Run inference on a (1, 1, 28, 28) normalized tensor."""
    with torch.no_grad():
        logits = model(tensor.to(device))
        probs = torch.softmax(logits, dim=1)[0].cpu()
        pred_digit = int(probs.argmax().item())
        confidence = float(probs[pred_digit].item())

    return {
        "predicted_digit": pred_digit,
        "confidence": round(confidence, 4),
        "probabilities": {str(i): round(float(probs[i].item()), 4) for i in range(10)},
    }


def predict_image(image_path: Path | str, model_path: Path | str = DEFAULT_MODEL_PATH) -> dict:
    """Predict handwritten digit from an image file."""
    model, device = load_trained_model(model_path)
    tensor, _ = preprocess_image(image_path)
    result = predict_tensor(tensor, model, device)
    result["image_path"] = str(image_path)
    return result


def predict_mnist_sample(index: int = 0, model_path: Path | str = DEFAULT_MODEL_PATH) -> dict:
    """Predict a specific image from the MNIST test set."""
    model, device = load_trained_model(model_path)
    test_ds = datasets.MNIST(
        root=str(DEFAULT_DATA_DIR), train=False, download=True, transform=_EVAL_TRANSFORM
    )
    if not (0 <= index < len(test_ds)):
        raise IndexError(f"Sample index {index} out of range [0, {len(test_ds) - 1}]")
    tensor, true_label = test_ds[index]
    result = predict_tensor(tensor.unsqueeze(0), model, device)
    result["sample_index"] = index
    result["true_digit"] = int(true_label)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict handwritten digits with DigitCNN.")
    parser.add_argument("--image", type=str, help="Path to a handwritten digit image.")
    parser.add_argument("--sample-index", type=int, default=0, help="MNIST test sample index (default: 0).")
    args = parser.parse_args()

    res = predict_image(args.image) if args.image else predict_mnist_sample(args.sample_index)
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
