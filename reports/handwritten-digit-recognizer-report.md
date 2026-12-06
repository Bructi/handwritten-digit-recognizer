# Handwritten Digit Recognizer (MNIST + CNN) — Project Report

**Program:** 1-Month Artificial Intelligence Internship — Codec Technologies  
**Project:** Handwritten Digit Recognizer using Convolutional Neural Networks  
**Author:** Aniket Dhoke  
**Date:** December 6, 2026  

---

## Gratitude & Acknowledgements

I would like to express my sincere gratitude to **Codec Technologies** for the opportunity to complete this **1-Month Artificial Intelligence Internship**. The structured tutorial sessions, curated learning resources, and hands-on project tracks enabled me to build and validate real-world computer vision and deep learning systems from scratch.

Thank you to the **Codec Technologies** mentors and team for their continuous support and encouragement throughout this internship.

---

## 1. Executive Summary

This project implements a PyTorch Convolutional Neural Network (**`DigitCNN`**) trained on the **MNIST** handwritten digit dataset (**60,000** training images and **10,000** held-out test images, 28×28 grayscale across digits `0–9`).

After **5 epochs** of training with affine data augmentation, `Adam` optimization, and cosine annealing learning-rate scheduling, the model achieved **99.35% test accuracy** (`0.0199` test loss) on the 10,000 MNIST test images.

---

## 2. Dataset Overview

- **Source:** MNIST (`torchvision.datasets.MNIST`)
- **Training Split:** 60,000 images (28×28 grayscale, augmented with ±8° rotation, ±6% translation, and 0.94–1.06 scaling)
- **Test Split:** 10,000 images (normalized with `mean=0.1307`, `std=0.3081`)
- **Classes:** Digits `0` through `9`

![Sample MNIST Handwritten Digits](../outputs/sample_digits.png)

---

## 3. CNN Architecture (`src/model.py`)

```mermaid
flowchart LR
    A["Input Image<br/>1 x 28 x 28"] --> B["Conv2d(1->32, 3x3)<br/>BatchNorm2d + ReLU + MaxPool(2)"]
    B --> C["Feature Map<br/>32 x 14 x 14"]
    C --> D["Conv2d(32->64, 3x3)<br/>BatchNorm2d + ReLU + MaxPool(2)"]
    D --> E["Feature Map<br/>64 x 7 x 7"]
    E --> F["Flatten + Dropout(0.25)<br/>Linear(3136->128) + ReLU"]
    F --> G["Dropout(0.25)<br/>Linear(128->10)"]
    G --> H["Softmax Probabilities<br/>Digits 0 - 9"]
```

---

## 4. Training Progression & Evaluation

| Epoch | Train Loss | Train Accuracy | Test Loss | Test Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.2638 | 91.71% | 0.0401 | 98.80% |
| 2 | 0.1100 | 96.67% | 0.0306 | 98.96% |
| 3 | 0.0846 | 97.36% | 0.0248 | 99.20% |
| 4 | 0.0703 | 97.81% | 0.0225 | 99.25% |
| **5** | **0.0615** | **98.12%** | **0.0199** | **99.35%** |

### Per-Digit Classification Report (10,000 Test Images)

| Digit | Precision | Recall | F1-Score | Support |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 0.9939 | 0.9969 | 0.9954 | 980 |
| **1** | 0.9956 | 0.9965 | 0.9960 | 1,135 |
| **2** | 0.9913 | 0.9961 | 0.9937 | 1,032 |
| **3** | 0.9960 | 0.9950 | 0.9955 | 1,010 |
| **4** | 0.9919 | 0.9969 | 0.9944 | 982 |
| **5** | 0.9955 | 0.9944 | 0.9950 | 892 |
| **6** | 0.9937 | 0.9896 | 0.9916 | 958 |
| **7** | 0.9884 | 0.9932 | 0.9908 | 1,028 |
| **8** | 0.9938 | 0.9887 | 0.9913 | 974 |
| **9** | 0.9950 | 0.9871 | 0.9910 | 1,009 |
| **Macro Avg** | **0.9935** | **0.9935** | **0.9935** | **10,000** |

![Training Curves](../outputs/training_curves.png)

![MNIST Confusion Matrix](../outputs/confusion_matrix.png)

![Test Predictions Grid](../outputs/predictions_grid.png)

---

## 5. CLI Inference & Automated Testing

### Sample CLI Output (`python -m src.predict --sample-index 0`)
- **Predicted Digit:** `7`
- **True Digit:** `7`
- **Confidence:** `1.0` (`100.0%`)

### Automated Test Suite (`pytest -v`)
- `test_digit_cnn_forward_shape` — **PASSED**
- `test_preprocess_image_inverts_light_background` — **PASSED**
- `test_predict_mnist_sample_and_image` — **PASSED**

**Result:** `3 passed in 26.87s`
