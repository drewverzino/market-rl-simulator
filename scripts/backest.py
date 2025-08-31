import pandas as pd
import numpy as np


class Backtest:
    def __init__(self, data_path="../data/raw/btc_usdt.csv", initial_balance=10000):
        self.data = pd.read_csv(data_path)
        self.balance = initial_balance
        self.position = 0
        self.trades = []

    def simple_moving_average_strategy(self, short_window=5, long_window=20):
        self.data["SMA_short"] = self.data["close"].rolling(
            window=short_window).mean()
        self.data["SMA_long"] = self.data["close"].rolling(
            window=long_window).mean()

        for i in range(long_window, len(self.data)):
            if self.data["SMA_short"][i] > self.data["SMA_long"][i] and self.position == 0:
                self.position = self.balance / float(self.data["close"][i])
                self.balance = 0
                self.trades.append(
                    ("BUY", self.data["timestamp"][i], self.data["close"][i]))
            elif self.data["SMA_short"][i] < self.data["SMA_long"][i] and self.position > 0:
                self.balance = self.position * float(self.data["close"][i])
                self.position = 0
                self.trades.append(
                    ("SELL", self.data["timestamp"][i], self.data["close"][i]))

        final_value = self.balance if self.position == 0 else self.position * \
            float(self.data["close"].iloc[-1])
        print(f"Final Portfolio Value: ${final_value:.2f}")
        return final_value


if __name__ == "__main__":
    backtester = Backtest()
    backtester.simple_moving_average_strategy()
