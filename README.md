# CIFAR-10 Image Classification with CNN

A convolutional neural network built with TensorFlow/Keras that classifies images from the CIFAR-10 dataset into 10 categories. Includes data augmentation, training with callbacks, and full evaluation via confusion matrix and classification report.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO-NAME/blob/main/CNN_for__CIFAR10.ipynb)

## Overview

This project trains a CNN from scratch on the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) — 60,000 32×32 color images across 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). The pipeline covers data loading and visualization, augmentation, model training with early stopping and learning-rate scheduling, and detailed performance evaluation.

## Model Architecture

A sequential CNN with three convolutional blocks of increasing depth:

- **Block 1:** 2× Conv2D (32 filters) → BatchNorm → MaxPooling → Dropout (0.25)
- **Block 2:** 2× Conv2D (64 filters) → BatchNorm → MaxPooling → Dropout (0.30)
- **Block 3:** 2× Conv2D (128 filters) → BatchNorm → MaxPooling → Dropout
- Dense classification head with softmax output over 10 classes

Trained with the Adam optimizer and categorical cross-entropy loss, using:
- **EarlyStopping** (patience=8, restores best weights)
- **ReduceLROnPlateau** (halves learning rate on plateau)
- **ModelCheckpoint** (saves best model by validation performance)

## Results

After 20 epochs:

| Metric | Score |
|---|---|
| Training accuracy | 82.0% |
| Validation accuracy | 81.7% |
| **Test accuracy** | **82%** |

Per-class performance (test set, 10,000 images):

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| airplane | 0.84 | 0.85 | 0.85 |
| automobile | 0.87 | 0.94 | 0.91 |
| bird | 0.76 | 0.78 | 0.77 |
| cat | 0.75 | 0.59 | 0.66 |
| deer | 0.78 | 0.83 | 0.80 |
| dog | 0.88 | 0.61 | 0.72 |
| frog | 0.73 | 0.94 | 0.82 |
| horse | 0.88 | 0.83 | 0.85 |
| ship | 0.92 | 0.89 | 0.91 |
| truck | 0.80 | 0.92 | 0.85 |

The model performs strongest on automobile, ship, and frog, and struggles most with cat and dog — a common confusion pattern in CIFAR-10 given their visual similarity.

## Tech Stack

- TensorFlow / Keras
- OpenCV
- NumPy, Pandas
- Matplotlib, Seaborn
- scikit-learn (confusion matrix, classification report)

## How to Run

**Option 1 — Google Colab (recommended)**
Click the "Open in Colab" badge above. The notebook mounts Google Drive to load the dataset, so you'll need your own copy of the CIFAR-10 data as a zip file in your Drive (update the `zip_path` variable to match your file location).

**Option 2 — Locally**
```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
pip install tensorflow opencv-python numpy pandas matplotlib seaborn scikit-learn
jupyter notebook CNN_for__CIFAR10.ipynb
```
Remove or adapt the `drive.mount()` cell if running outside Colab, and point the dataset paths to a local copy of CIFAR-10.

## Project Structure

```
.
├── CNN_for__CIFAR10.ipynb   # Main notebook: data loading, training, evaluation
└── README.md
```

## Author

Teja Vamsi Devalla
