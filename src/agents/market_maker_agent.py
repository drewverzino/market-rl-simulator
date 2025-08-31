"""
Market‑maker agent: keeps roughly ⅓ of portfolio value in each asset, providing
liquidity on both sides of the book.  Outputs a target‑allocation vector so it
fits the same interface used by BaselineAgent / RLAgent.
"""

import numpy as np


class MarketMakerAgent:
    def __init__(self):
        # equal weights across three assets
        self.target = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float32)

    def get_action(self, observation: np.ndarray) -> np.ndarray:
        """
        Observation = [prices (3), current holdings (3)] – we ignore it here
        and simply stay market‑neutral / balanced.
        """
        return self.target