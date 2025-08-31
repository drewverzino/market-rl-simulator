from __future__ import annotations

import numpy as np
import gym
from gym import spaces
from typing import Dict, List
from src.order_book import OrderBook


class MarketEnv(gym.Env):
    metadata = {"render.modes": ["human"]}

    # ------------------------------------------------------------------ #
    # Constructor
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        market_data,                        # Pandas DataFrame w/ columns ["SPY","Bonds","BTC"]
        agent_ids: List[str],
        *,
        initial_cash: float = 100_000,
        inventory_init: Dict[str, Dict[str, float]] | None = None,
        gbm_sigma: float | Dict[str, float] = 0.01,   # daily vol
        gbm_mu: float = 0.0,
        dt: float = 1 / 252,
    ):
        super().__init__()

        self.market_data = market_data.reset_index(drop=True)
        self.agent_ids = agent_ids
        self.assets = ["SPY", "Bonds", "BTC"]

        # Cash & inventory
        self.initial_cash = float(initial_cash)
        self.inv_init = inventory_init or {}

        # GBM parameters
        if isinstance(gbm_sigma, (int, float)):
            self.sigma = {a: float(gbm_sigma) for a in self.assets}
        else:
            self.sigma = {a: float(gbm_sigma[a]) for a in self.assets}
        self.mu = float(gbm_mu)
        self.dt = float(dt)

        # Order book
        self.order_book = OrderBook()

        # Portfolios: set in reset()
        self.portfolios: Dict[str, Dict[str, float]] = {}
        self._reset_portfolios()

        # Gym spaces (shared by all agents)
        self.action_space = spaces.Box(0.0, 1.0, shape=(3,), dtype=np.float32)   # allocation
        self.observation_space = spaces.Box(0.0, np.inf, shape=(6,), dtype=np.float32)

        self.current_step = 0

    def _reset_portfolios(self):
        """Initialise cash and optional starting inventory per agent."""
        self.portfolios = {}
        for aid in self.agent_ids:
            p = {a: 0.0 for a in self.assets}
            if aid in self.inv_init:
                for a, qty in self.inv_init[aid].items():
                    p[a] = float(qty)
            p["cash"] = self.initial_cash
            self.portfolios[aid] = p

    def _gbm_bump(self, base_prices: Dict[str, float]) -> Dict[str, float]:
        """Apply one‑step GBM bump to each asset price."""
        out = {}
        for a, px in base_prices.items():
            eps = np.random.normal()
            bump = np.exp((self.mu - 0.5 * self.sigma[a] ** 2) * self.dt +
                          self.sigma[a] * np.sqrt(self.dt) * eps)
            out[a] = px * bump
        return out

    def _get_prices(self) -> Dict[str, float]:
        row = self.market_data.loc[self.current_step]
        raw = {a: row[a] for a in self.assets}
        return self._gbm_bump(raw)

    def _obs_for(self, aid: str, prices: Dict[str, float]) -> np.ndarray:
        return np.concatenate(
            [
                np.array([prices[a] for a in self.assets], dtype=np.float32),
                np.array([self.portfolios[aid][a] for a in self.assets], dtype=np.float32),
            ]
        )

    # ------------------------------------------------------------------ #
    # Gym API
    # ------------------------------------------------------------------ #
    def reset(self):
        self.current_step = 0
        self.order_book.reset()
        self._reset_portfolios()
        prices = self._get_prices()
        return {aid: self._obs_for(aid, prices) for aid in self.agent_ids}

    def step(self, actions: Dict[str, np.ndarray]):
        """
        actions: {agent_id : allocation_vector (len=3)}.
        Each vector is normalized internally.
        """
        prices = self._get_prices()

        # -------- submit orders to order book -------- #
        for aid, alloc in actions.items():
            alloc = np.asarray(alloc, dtype=np.float32)
            if alloc.sum() > 0:
                alloc = alloc / alloc.sum()

            port = self.portfolios[aid]
            port_val = port["cash"] + sum(port[a] * prices[a] for a in self.assets)
            target_val = {a: alloc[i] * port_val for i, a in enumerate(self.assets)}
            cur_val = {a: port[a] * prices[a] for a in self.assets}

            for asset in self.assets:
                diff = target_val[asset] - cur_val[asset]
                if abs(diff) < 1e-2:
                    continue
                qty = diff / prices[asset]
                side = "buy" if qty > 0 else "sell"
                self.order_book.place_order(aid, asset, side, abs(qty), prices[asset])

        # -------- match orders -------- #
        fills, open_bids, open_asks = self.order_book.match_orders()

        # agent‑to‑agent fills
        for buyer, seller, asset, price, qty in fills:
            notional = price * qty
            # buyer
            self.portfolios[buyer][asset] += qty
            self.portfolios[buyer]["cash"] -= notional
            # seller
            self.portfolios[seller][asset] -= qty
            self.portfolios[seller]["cash"] += notional

        # -------- fill leftovers against infinite pool -------- #
        for asset, book in open_bids.items():          # unmet buys
            for buyer, qty, _px in book:
                notional = qty * prices[asset]
                pf = self.portfolios[buyer]
                if pf["cash"] >= notional:
                    pf[asset] += qty
                    pf["cash"] -= notional

        for asset, book in open_asks.items():          # unmet sells
            for seller, qty, _px in book:
                pf = self.portfolios[seller]
                if pf[asset] >= qty:
                    pf[asset] -= qty
                    pf["cash"] += qty * prices[asset]

        # clear book for next step
        self.order_book.reset()

        # -------- advance time -------- #
        self.current_step += 1
        done = self.current_step >= len(self.market_data) - 1

        # rewards = current MTM portfolio value
        rewards = {
            aid: self.portfolios[aid]["cash"] +
            sum(self.portfolios[aid][a] * prices[a] for a in self.assets)
            for aid in self.agent_ids
        }
        obs = {aid: self._obs_for(aid, prices) for aid in self.agent_ids}
        return obs, rewards, done, {}

    # ------------------------------------------------------------------ #
    def render(self, mode="human"):
        prices = self._get_prices()
        for aid in self.agent_ids:
            value = (
                self.portfolios[aid]["cash"] +
                sum(self.portfolios[aid][a] * prices[a] for a in self.assets)
            )
            print(f"{aid:<10} value: ${value:,.2f}")