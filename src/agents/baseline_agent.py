import numpy as np

class BaselineAgent:
    def __init__(self):
        # SPY 60 %, Bonds 40 %, BTC 0 %
        self.alloc = np.array([0.6, 0.4, 0.0], dtype=np.float32)

    def get_action(self, observation):
        return self.alloc