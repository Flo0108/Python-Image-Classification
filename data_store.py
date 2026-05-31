class LabelStore:
    def __init__(self):
        self.data = {}

    def add(self, x, y, cls):
        self.data.setdefault(cls, []).append((x, y))

    def clear(self):
        self.data = {}

    def get(self):
        return self.data