# CLIP Interactive Image Segmentation Tool

Interactive semi-supervised image segmentation using CLIP embeddings and a lightweight sklearn classifier.

Users can:

- Load an image
- Create arbitrary classes
- Label sample pixels interactively
- Train a classifier from labeled examples
- Predict the remaining image
- Export binary masks per class

---

## Features

- OpenCLIP feature extraction
- Logistic Regression classifier
- Interactive Tkinter UI
- Unlimited user-defined classes
- Export individual class masks
- Overlay visualization
- GPU acceleration via PyTorch (optional)

---

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run

```bash
python main.py
```

---

## Workflow

### 1. Load Image

Click:

```text
Load Image
```

Select an image from disk.

---

### 2. Create Classes

Click:

```text
+ Class
```

Create as many classes as needed.

Examples:

- Grass
- Trees
- Buildings
- Water
- Roads

---

### 3. Label Samples

Select a class and click on representative pixels.

More samples generally improve classification quality.

---

### 4. Train

Click:

```text
Train
```

CLIP embeddings are extracted from all labeled points and used to train a Logistic Regression classifier.

---

### 5. Predict

Click:

```text
Show Result
```

The classifier predicts the class of image patches across the entire image.

---

### 6. Export

Click:

```text
Export Masks
```

Outputs:

```text
export_masks/
│
├── original.png
├── overlay.png
├── class_0.png
├── class_1.png
├── class_2.png
└── ...
```

Each class mask is exported as a binary black/white image.

---

## How It Works

### Training

User labels:

```text
(x,y) -> class
```

For each sample:

1. Extract image patch
2. Compute CLIP embedding
3. Train Logistic Regression

---

### Prediction

For each image location:

1. Extract patch
2. Compute CLIP embedding
3. Predict class
4. Fill output mask

---

## Notes

Prediction quality depends on:

- Number of labeled samples
- Patch size
- Prediction stride
- CLIP model used

Smaller strides produce higher resolution masks but require more computation.

---

## Future Ideas

- Brush labeling
- Polygon labeling
- Undo/redo
- Session save/load
- Fine-tuning CLIP
- SAM integration
- U-Net training export
- Multi-threaded prediction
- Real-time progress bar"# Python-Image-Classification" 
