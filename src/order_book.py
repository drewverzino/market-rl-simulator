"""
Very light limit‑order book: price‑time priority, immediate bilateral matching.
"""

from collections import defaultdict
from typing import List, Tuple


class OrderBook:
    def __init__(self):
        self.reset()

    # fmt: off
    def reset(self):
        self.bids = defaultdict(list)   # asset → [(agent, qty, limit_price)]
        self.asks = defaultdict(list)   # asset → [(agent, qty, limit_price)]
    # fmt: on

    # ------------------------------------------------------------------ #
    def place_order(self, agent: str, asset: str, side: str, qty: float, price: float):
        order = (agent, qty, price)
        (self.bids if side == "buy" else self.asks)[asset].append(order)

    # ------------------------------------------------------------------ #
    def match_orders(self):
        """
        Matches bids & asks by price‑time priority.

        Returns
        -------
        fills : list[tuple(buyer, seller, asset, exec_price, qty)]
        open_bids : dict[asset, list[(agent, qty, limit_price)]]
        open_asks : dict[asset, list[(agent, qty, limit_price)]]
        """
        fills = []
        for asset in list(self.bids.keys() | self.asks.keys()):
            bids = sorted(self.bids[asset], key=lambda x: (-x[2],))   # high→low price
            asks = sorted(self.asks[asset], key=lambda x: (x[2],))    # low→high price

            while bids and asks and bids[0][2] >= asks[0][2]:
                b_agent, b_qty, b_px = bids[0]
                s_agent, s_qty, s_px = asks[0]
                qty = min(b_qty, s_qty)
                exec_price = (b_px + s_px) / 2.0

                fills.append((b_agent, s_agent, asset, exec_price, qty))

                if b_qty > qty:
                    bids[0] = (b_agent, b_qty - qty, b_px)
                else:
                    bids.pop(0)
                if s_qty > qty:
                    asks[0] = (s_agent, s_qty - qty, s_px)
                else:
                    asks.pop(0)

            self.bids[asset] = bids
            self.asks[asset] = asks

        return fills, self.bids, self.asks