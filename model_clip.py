import numpy as np
import torch
import open_clip
import time
from collections import Counter
from sklearn.linear_model import LogisticRegression


class ClipModel:
    def __init__(self):
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(self.device)
        self.model.eval()

        self.clf = LogisticRegression(
            max_iter=2000,
            verbose=0  # set to 1 or 2 if you want sklearn internal logs
        )

    def log(self, msg):
        print(f"[ClipModel] {msg}")

    def embed(self, patch):
        with torch.no_grad():
            feat = self.model.encode_image(patch)
        return feat.cpu().numpy().flatten()

    # -----------------------------
    # TRAIN WITH LOGGING
    # -----------------------------
    def train(self, X, y):
        t0 = time.time()

        self.log("Starting training")
        self.log(f"Samples: {len(X)}")
        self.log(f"Feature dim: {X.shape[1] if len(X) else 'unknown'}")

        # class distribution
        dist = Counter(y)
        self.log(f"Class distribution: {dict(dist)}")

        # sanity checks
        if len(X) == 0:
            self.log("ERROR: empty dataset")
            return

        if len(dist) < 2:
            self.log("WARNING: only one class present")

        # fit
        self.log("Fitting LogisticRegression...")
        self.clf.fit(X, y)

        dt = time.time() - t0
        self.log(f"Training complete in {dt:.2f}s")

    # -----------------------------
    # PREDICT
    # -----------------------------
    def predict(self, x):
        return self.clf.predict(x)[0]