import pandas as pd
import yfinance as yf
from pathlib import Path


class YahooDataFetcher:
    """Class responsible for fetching historical price data."""

    def __init__(
        self, tickers, date_start, date_end, interval="1d", base_dir=Path("./data/raw")
    ) -> None:
        self.tickers = tickers
        self.date_start = date_start
        self.date_end = date_end
        self.interval = interval
        self.base_dir = base_dir
        self.data = {}

    def fetch(self) -> dict:
        """Fetch historical price data for the specified tickers and date range."""
        for ticker in self.tickers:
            print(
                f"Fetching data for {ticker} from {self.date_start} to {self.date_end}"
            )
            df = self._get_data_yf_ticker(ticker)
            file_path = self._ticker_to_path(ticker)
            df.to_csv(file_path, sep=",", index=True, encoding="utf-8")
            self.data[ticker] = df
            print(f"Data saved for {ticker} in {file_path}")
        return self.data

    def _ticker_to_path(self, ticker: str) -> Path:
        """Return CSV file path given ticker."""
        return self.base_dir / f"{ticker.replace('^', '')}.csv"

    def _get_data_yf_ticker(self, ticker) -> pd.DataFrame:
        """Fetch price data for the given ticker from Yahoo Finance."""
        df = yf.download(
            tickers=ticker,
            interval=self.interval,
            start=self.date_start,
            end=self.date_end,
        )
        
        # Handle empty DataFrames for non-existent tickers
        if df.empty:
            # Create an empty DataFrame with the expected columns
            return pd.DataFrame(columns=["Close", "High", "Low", "Open", "Volume"])
        
        # Process valid data
        df.index.name = "Date"
        df.columns = ["Close", "High", "Low", "Open", "Volume"]
        return df


if __name__ == "__main__":
    tickers = ["SPY", "^TNX", "^GSPC", "BTC-USD"]
    date_start = pd.Timestamp(year=2015, month=1, day=1)
    date_end = pd.Timestamp(year=2025, month=1, day=1)

    fetcher = YahooDataFetcher(tickers, date_start, date_end)
    fetcher.fetch()
