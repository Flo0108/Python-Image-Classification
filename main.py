# main.py
import numpy as np
import torch
from PIL import Image
import cv2

from LabelStore import LabelStore
from ClipSegModel import ClipSegModel
from LabelUI import LabelUI

img_path = "test_image/sat_01.jpg"
img = Image.open(img_path).convert("RGB")
img_np = np.array(img)

H, W = img_np.shape[:2]

store = LabelStore()
model = ClipSegModel()
ui = LabelUI(img_path, store)

mask = np.zeros((H, W))

while True:
    action = ui.run()

    if action == "exit":
        break

    if action == "train":
        print("Training...")

        X, y = model.build_dataset(img, store.get())
        model.train(X, y)

        print("Predicting...")

        stride = 16
        patch_size = 32

        mask = np.zeros((H, W))

        with torch.no_grad():
            for i in range(0, H, stride):
                for j in range(0, W, stride):

                    patch = model._patch(img, j, i, patch_size)
                    feat = model.embed(img, patch)

                    pred = model.predict(feat)

                    mask[i:i+stride, j:j+stride] = pred

        cv2.imshow("mask", (mask * 80).astype(np.uint8))
        cv2.waitKey(1)

cv2.destroyAllWindows()