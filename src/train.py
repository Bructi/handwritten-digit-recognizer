"""Train and evaluate DigitCNN on the MNIST handwritten digit dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from src.dataset import DEFAULT_DATA_DIR, get_mnist_dataloaders
from src.model import DigitCNN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _plot_sample_digits(dataset, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
    for i, ax in enumerate(axes.flat):
        img, label = dataset.data[i].numpy(), int(dataset.targets[i])
        ax.imshow(img, cmap="gray")
        ax.set_title(f"Label: {label}", fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.suptitle("Sample MNIST Handwritten Digits", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_training_curves(history: list[dict], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    test_loss = [h["test_loss"] for h in history]
    train_acc = [h["train_acc"] * 100 for h in history]
    test_acc = [h["test_acc"] * 100 for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(epochs, train_loss, marker="o", label="Train Loss")
    ax1.plot(epochs, test_loss, marker="s", label="Test Loss")
    ax1.set_title("Cross-Entropy Loss", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.25)

    ax2.plot(epochs, train_acc, marker="o", label="Train Accuracy")
    ax2.plot(epochs, test_acc, marker="s", label="Test Accuracy")
    ax2.set_title("Classification Accuracy (%)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(y_true: list[int], y_pred: list[int], out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title("MNIST Test Set Confusion Matrix (10,000 Images)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("True Digit")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_predictions_grid(dataset, preds: list[int], confs: list[float], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.8))
    for i, ax in enumerate(axes.flat):
        img = dataset.data[i].numpy()
        true_lbl = int(dataset.targets[i])
        pred_lbl = preds[i]
        conf = confs[i] * 100
        color = "#1b8a3e" if pred_lbl == true_lbl else "#c0392b"
        ax.imshow(img, cmap="gray")
        ax.set_title(f"Pred: {pred_lbl} ({conf:.1f}%)\nTrue: {true_lbl}", fontsize=9, color=color)
        ax.axis("off")
    fig.suptitle("MNIST CNN Test Predictions", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate(model: nn.Module, loader, criterion: nn.Module, device: torch.device):
    """Evaluate model on a DataLoader and return loss, accuracy, targets, preds, confidences."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_targets: list[int] = []
    all_preds: list[int] = []
    all_confs: list[float] = []

    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            total_loss += loss.item() * images.size(0)

            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            correct += int((preds == targets).sum().item())
            total += images.size(0)

            all_targets.extend(targets.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_confs.extend(confs.cpu().tolist())

    return total_loss / total, correct / total, all_targets, all_preds, all_confs


def train_and_evaluate(
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> dict:
    """Train DigitCNN on MNIST, evaluate on test split, and save model + plots."""
    _set_seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, train_ds, test_ds = get_mnist_dataloaders(
        data_dir=data_dir, batch_size=batch_size
    )

    _plot_sample_digits(train_ds, OUTPUTS_DIR / "sample_digits.png")

    model = DigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history: list[dict] = []
    best_acc = -1.0
    best_model_path = MODELS_DIR / "mnist_cnn.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += images.size(0)

        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total

        test_loss, test_acc, y_true, y_pred, y_conf = evaluate(model, test_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "test_loss": round(test_loss, 4),
                "test_acc": round(test_acc, 4),
            }
        )
        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
            f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc*100:.2f}%"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "test_acc": round(test_acc, 4),
                    "epochs": epochs,
                },
                best_model_path,
            )

    # Load best checkpoint for final report & plots
    ckpt = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    final_loss, final_acc, y_true, y_pred, y_conf = evaluate(model, test_loader, criterion, device)

    _plot_training_curves(history, OUTPUTS_DIR / "training_curves.png")
    _plot_confusion_matrix(y_true, y_pred, OUTPUTS_DIR / "confusion_matrix.png")
    _plot_predictions_grid(test_ds, y_pred, y_conf, OUTPUTS_DIR / "predictions_grid.png")

    report = classification_report(y_true, y_pred, digits=4, output_dict=True)
    summary = {
        "dataset": "MNIST",
        "train_size": len(train_ds),
        "test_size": len(test_ds),
        "epochs": epochs,
        "device": str(device),
        "best_test_accuracy": round(final_acc, 4),
        "final_test_loss": round(final_loss, 4),
        "model_path": str(best_model_path),
        "history": history,
        "classification_report": report,
    }

    with (MODELS_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest MNIST Test Accuracy: {final_acc*100:.2f}%")
    print(f"Saved model to: {best_model_path}")
    print(f"Saved plots to: {OUTPUTS_DIR}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DigitCNN on MNIST.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs (default: 5).")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3).")
    args = parser.parse_args()
    train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
