import tkinter as tk
from tkinter import filedialog
import numpy as np
import torch
from PIL import Image, ImageTk
import model_clip
from sklearn.linear_model import LogisticRegression
import time
import math

import os




# -----------------------------
# APP
# -----------------------------
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("CLIP Label Tool")



        # state
        self.img = None
        self.img_np = None
        self.mask = None

        self.store = {}  # cls -> points
        self.current_class = 0
        self.mode = "label"

        self.model = model_clip.ClipModel()

        # ---------------- UI ----------------
        self.canvas = tk.Canvas(root, width=800, height=600)
        self.canvas.pack()

        btn_frame = tk.Frame(root)
        btn_frame.pack()

        self.classes = []          # list of class names (or ids)
        self.current_class = None  # active class index

        self.class_frame = tk.Frame(self.root)
        self.class_frame.pack()

        tk.Button(btn_frame, text="Load Image", command=self.load_image).pack(side="left")
        tk.Button(btn_frame, text="Train", command=self.train).pack(side="left")
        tk.Button(btn_frame, text="Show Result", command=self.predict).pack(side="left")
        tk.Button(btn_frame, text="Export Masks", command=self.export_masks).pack(side="left")

        tk.Button(
            btn_frame,
            text="+ Class",
            command=self.add_class
        ).pack(side="left")


        # mouse
        self.canvas.bind("<Button-1>", self.click)

    # ---------------- IMAGE ----------------
    def load_image(self):
        path = filedialog.askopenfilename()
        if not path:
            return

        self.img = Image.open(path).convert("RGB")
        self.img_np = np.array(self.img)

        self.draw_image(self.img)

    # ---------------- DRAW ----------------
    def draw_image(self, img, overlay=None):
        self.tk_img = ImageTk.PhotoImage(img.resize((800, 600)))
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)

        if overlay is not None:
            ov = Image.fromarray(overlay).resize((800, 600))
            self.tk_overlay = ImageTk.PhotoImage(ov)
            self.canvas.create_image(0, 0, anchor="nw", image=self.tk_overlay)

    # ---------------- LABELING ----------------
    def click(self, event):
        if self.img is None:
            return

        x = int(event.x * self.img.width / 800)
        y = int(event.y * self.img.height / 600)

        self.store.setdefault(self.current_class, []).append((x, y))

        self.draw_labels()

    def draw_labels(self):
        img = self.img.copy()

        for cls, pts in self.store.items():
            for x, y in pts:
                color = [(0,255,0),(255,0,0),(0,0,255)][cls % 3]
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        px, py = x+dx, y+dy
                        if 0 <= px < img.width and 0 <= py < img.height:
                            img.putpixel((px, py), color)

        self.draw_image(img)

    # ---------------- CLASS ----------------
    def set_class(self, c):
        self.current_class = c

    def add_class(self):
        cls_id = len(self.classes)
        name = f"Class {cls_id}"

        self.classes.append(name)
        self.store[cls_id] = []

        self.current_class = cls_id
        self.ui_refresh_classes()

    def ui_refresh_classes(self):
        # clear old buttons
        for w in self.class_frame.winfo_children():
            w.destroy()

        for i, name in enumerate(self.classes):
            tk.Button(
                self.class_frame,
                text=name,
                command=lambda i=i: self.set_class(i)
            ).pack(side="left")

    # ---------------- PATCH ----------------
    def patch(self, x, y, size=32):
        patch = self.img.crop((
            max(0, x-size//2),
            max(0, y-size//2),
            min(self.img.width, x+size//2),
            min(self.img.height, y+size//2)
        ))
        return self.model.preprocess(patch).unsqueeze(0).to(self.model.device)

    # ---------------- TRAIN ----------------
    def train(self):
        X, Y = [], []

        for cls, pts in self.store.items():
            for x, y in pts:
                feat = self.model.embed(self.patch(x, y))
                X.append(feat)
                Y.append(cls)

        X = np.array(X)
        Y = np.array(Y)

        self.model.train(X, Y)

    def predict(self):
        import time
        import torch
        import numpy as np

        H, W = self.img_np.shape[:2]
        mask = np.zeros((H, W))

        stride = 16

        patches = []
        coords = []

        total = (H // stride) * (W // stride)
        done = 0

        t0 = time.time()
        last_log = 0

        # -----------------------------
        # 1. COLLECT PATCHES
        # -----------------------------
        for i in range(0, H, stride):
            if i % 10 == 0:
                print(f"[Predict] Classified {i}} patches")            
            for j in range(0, W, stride):

                patches.append(self.patch(j, i))
                coords.append((i, j))



        # -----------------------------
        # 2. BATCH INFERENCE
        # -----------------------------
        batch = torch.cat(patches, dim=0).to(self.model.device)

        with torch.no_grad():
            feats = self.model.model.encode_image(batch)
            feats = feats.cpu().numpy()

        print(f"[Predict] CLIP embedding done: {len(feats)} patches")

        # -----------------------------
        # 3. CLASSIFICATION + MAPPING
        # -----------------------------
        for idx, ((i, j), feat) in enumerate(zip(coords, feats)):

            if idx % 50 == 0:
                print(f"[Predict] Classified {idx}/{len(feats)} patches")

            pred = self.model.predict(feat.reshape(1, -1))

            mask[i:i+stride, j:j+stride] = pred

            done += 1

            # -----------------------------
            # PROGRESS LOGGING
            # -----------------------------
            if done - last_log > 200 or done % max(1, total // 100) == 0:
                elapsed = time.time() - t0
                speed = done / elapsed if elapsed > 0 else 0
                remaining = (total - done) / speed if speed > 0 else 0

                print(
                    f"Progress: {done}/{total} "
                    f"({done/total*100:.1f}%) "
                    f"| {speed:.1f} patches/s "
                    f"| ETA {remaining:.1f}s"
                )

                last_log = done

        # -----------------------------
        # FINAL RENDER
        # -----------------------------
        self.mask = mask
        self.show_mask(mask)

    # ---------------- SHOW RESULT ----------------
    def show_mask(self, mask):
        self.mask = mask  # <-- CRITICAL FIX

        norm = (mask * 80).astype(np.uint8)
        overlay = np.stack([norm]*3, axis=-1)

        self.draw_image(self.img, overlay)


    def export_masks(self, out_dir="export_masks"):
        if self.mask is None:
            print("[Export] No mask available")
            return
        

        orig_path = os.path.join(out_dir, "original.png")
        self.img.save(orig_path)
        print(f"[Export] Saved {orig_path}")

        os.makedirs(out_dir, exist_ok=True)

        mask = self.mask.astype(np.int32)

        classes = np.unique(mask)
        print(f"[Export] Found classes: {classes}")

        for cls in classes:
            binary = (mask == cls).astype(np.uint8) * 255

            img = Image.fromarray(binary)

            path = os.path.join(out_dir, f"class_{cls}.png")
            img.save(path)

            print(f"[Export] Saved {path}")


        color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)

        colors = [
            (0,255,0),
            (255,0,0),
            (0,0,255),
            (255,0,255),
            (0,0,255),

        ]

        for cls in classes:
            color_mask[mask == cls] = colors[cls % len(colors)]

        Image.fromarray(color_mask).save(os.path.join(out_dir, "overlay.png"))



# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()