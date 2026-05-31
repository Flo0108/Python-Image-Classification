import time

class Logger:
    def __init__(self):
        self.t0 = time.time()

    def log(self, msg):
        print(f"[{time.time()-self.t0:6.2f}s] {msg}")