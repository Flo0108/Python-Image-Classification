import tkinter as tk
from tkinter import filedialog

class UIController:
    def __init__(self, app):
        self.app = app

        self.root = tk.Tk()
        self.root.title("Segmentation Labeller")

        # ---------------- UI STATE LABEL ----------------
        self.status = tk.Label(self.root, text="No image loaded")
        self.status.pack()

        # ---------------- LOAD IMAGE ----------------
        tk.Button(self.root, text="Load Image", command=self.load_image).pack()

        # ---------------- CLASS SELECT ----------------
        self.class_var = tk.IntVar(value=0)

        tk.Label(self.root, text="Class").pack()
        for i in range(3):
            tk.Radiobutton(
                self.root,
                text=f"Class {i}",
                variable=self.class_var,
                value=i,
                command=self.set_class
            ).pack()

        # ---------------- ACTIONS ----------------
        tk.Button(self.root, text="Start Labeling", command=self.start_labeling).pack()
        tk.Button(self.root, text="Train", command=self.train).pack()
        tk.Button(self.root, text="Show Result", command=self.show_result).pack()

        tk.Button(self.root, text="Exit", command=self.root.quit).pack()

    # ---------------- CALLBACKS ----------------

    def load_image(self):
        path = filedialog.askopenfilename()

        if not path:
            return

        self.app.load_image(path)
        self.status.config(text=f"Loaded: {path}")

    def set_class(self):
        self.app.current_class = self.class_var.get()

    def start_labeling(self):
        self.app.state = "label"

    def train(self):
        self.app.train()
        self.app.predict()

    def show_result(self):
        self.app.state = "result"

    def run(self):
        self.root.mainloop()