import cv2
import numpy as np

class OpenCVLabelUI:
    def __init__(self, img_np, store):
        self.img = img_np
        self.store = store

        self.vis = None
        self.current_class = 0
        self.brush = 3

        cv2.namedWindow("label")

    def set_mouse(self):
        def mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN or (flags & cv2.EVENT_FLAG_LBUTTON):
                for dx in range(-self.brush, self.brush+1):
                    for dy in range(-self.brush, self.brush+1):
                        self.store.add(x+dx, y+dy, self.current_class)
                self.render()

        cv2.setMouseCallback("label", mouse)

    def render(self):
        self.vis = self.img.copy()
        colors = [(0,255,0),(0,0,255),(255,0,0),(255,255,0)]

        for cls, pts in self.store.get().items():
            for x, y in pts:
                cv2.circle(self.vis, (x, y), 1, colors[cls % 4], -1)

        cv2.putText(
            self.vis,
            "0/1/2 class | T=train | R=result",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255,255,255),
            2
        )

    def run(self):
        self.set_mouse()
        self.render()

        while True:
            cv2.imshow("label", self.vis)
            key = cv2.waitKey(1) & 0xFF

            if key in [ord('0'), ord('1'), ord('2')]:
                self.current_class = int(chr(key))

            if key == ord('t'):
                return "train"

            if key == ord('r'):
                return "result"

            if key == 27:
                return "exit"