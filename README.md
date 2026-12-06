# Handwritten Digit Recognizer (MNIST + CNN)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![MNIST Accuracy](https://img.shields.io/badge/MNIST%20Test%20Accuracy-99.35%25-27a644)
![Tests](https://img.shields.io/badge/pytest-3%20passed-27a644)
![Internship](https://img.shields.io/badge/Codec%20Technologies-AI%20Internship-533afd)

A PyTorch Convolutional Neural Network (**`DigitCNN`**) trained on the **MNIST** handwritten digit dataset (**60,000** training images / **10,000** held-out test images) to classify digits `0–9`, achieving **99.35% test accuracy** in 5 epochs.

> **Acknowledgements:** Built as Project 2 for the **1-Month Artificial Intelligence Internship** at **Codec Technologies**. Thank you to Codec Technologies for the structured tutorials, learning materials, and mentorship.

---

## Key Highlights

- **CNN Architecture (`src/model.py`)**: Two convolutional blocks (`Conv2d` → `BatchNorm2d` → `ReLU` → `MaxPool2d`) followed by `Dropout(0.25)` and fully connected classification layers (`3,136 → 128 → 10`).
- **Augmentation & Custom Image Preprocessing (`src/dataset.py`)**: Applies light affine augmentation (±8° rotation, ±6% translation, 0.94–1.06 scale) during training and automatically inverts/resizes custom light-background images to 28×28 grayscale.
- **Training & Evaluation (`src/train.py`)**: Uses `Adam` + `CosineAnnealingLR`, saves the best checkpoint (`models/mnist_cnn.pt`), exports `models/metrics.json`, and generates 4 visual plots in `outputs/`.
- **CLI Inference (`src/predict.py`)**: Supports evaluating any MNIST test image (`--sample-index`) or predicting custom handwritten digit images (`--image`).
- **Interactive Showcase & Report (`reports/`)**: Includes a full [Markdown Report](reports/handwritten-digit-recognizer-report.md) and a Light-Theme [Interactive HTML Showcase](reports/handwritten-digit-recognizer-showcase.html) with a live 28×28 drawing canvas.

---

## Training Progression & Results

| Epoch | Train Loss | Train Accuracy | Test Loss | Test Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.2638 | 91.71% | 0.0401 | 98.80% |
| 2 | 0.1100 | 96.67% | 0.0306 | 98.96% |
| 3 | 0.0846 | 97.36% | 0.0248 | 99.20% |
| 4 | 0.0703 | 97.81% | 0.0225 | 99.25% |
| **5** | **0.0615** | **98.12%** | **0.0199** | **99.35%** |

### Visual Outputs

| Training Curves | Confusion Matrix (10,000 Test Images) | Test Predictions Grid |
| :---: | :---: | :---: |
| ![Training Curves](outputs/training_curves.png) | ![Confusion Matrix](outputs/confusion_matrix.png) | ![Test Predictions](outputs/predictions_grid.png) |

---

## Project Structure

```text
handwritten-digit-recognizer/
├── models/
│   └── metrics.json                       # Epoch history & per-digit classification report
├── outputs/
│   ├── sample_digits.png                  # Sample MNIST digits
│   ├── training_curves.png                # Train/test loss & accuracy curves
│   ├── confusion_matrix.png               # 10x10 confusion matrix heatmap
│   └── predictions_grid.png               # Sample predictions with confidence scores
├── reports/
│   ├── handwritten-digit-recognizer-report.md
│   └── handwritten-digit-recognizer-showcase.html
├── src/
│   ├── __init__.py
│   ├── dataset.py                         # MNIST DataLoaders & image preprocessing
│   ├── model.py                           # DigitCNN architecture
│   ├── train.py                           # Training loop, evaluation & plotting
│   └── predict.py                         # CLI inference (--sample-index / --image)
├── tests/
│   └── test_digit_recognizer.py           # Pytest unit & integration suite
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/Bructi/handwritten-digit-recognizer.git
cd handwritten-digit-recognizer

# 2. Create & activate a Python 3.12 virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download MNIST & train DigitCNN (5 epochs)
python -m src.train --epochs 5

# 5. Predict on an MNIST test sample
python -m src.predict --sample-index 0

# 6. Predict on a custom digit image
python -m src.predict --image path/to/digit.png

# 7. Run automated tests
pytest -v
```

---

## Example CLI Output

```text
predicted_digit: 7
confidence: 1.0
probabilities: {'0': 0.0, '1': 0.0, '2': 0.0, '3': 0.0, '4': 0.0, '5': 0.0, '6': 0.0, '7': 1.0, '8': 0.0, '9': 0.0}
sample_index: 0
true_digit: 7
```

---

## Author

**Aniket Dhoke**  
1-Month Artificial Intelligence Internship — **Codec Technologies**
