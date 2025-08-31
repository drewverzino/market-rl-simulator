import pandas as pd
import os

def load_market_data(data_dir='data/raw'):
    """
    Loads and merges CSV files from data/raw into a single DataFrame with columns:
    [Date, SPY, Bonds, BTC].
    """

    # Paths to your raw CSVs
    spy_path = os.path.join(data_dir, "SPY.csv")         # SPY prices
    tnx_path = os.path.join(data_dir, "TNX.csv")         # 10-year Treasury
    btc_path = os.path.join(data_dir, "BTC-USD.csv")     # Bitcoin

    # Read each CSV, parse dates, and rename columns to unify them
    spy_df = pd.read_csv(spy_path, parse_dates=["Date"])[["Date", "Close"]]
    spy_df.rename(columns={"Close": "SPY"}, inplace=True)

    tnx_df = pd.read_csv(tnx_path, parse_dates=["Date"])[["Date", "Close"]]
    tnx_df.rename(columns={"Close": "Bonds"}, inplace=True)

    btc_df = pd.read_csv(btc_path, parse_dates=["Date"])[["Date", "Close"]]
    btc_df.rename(columns={"Close": "BTC"}, inplace=True)

    # Merge on Date (inner join to keep only common dates)
    df = pd.merge(spy_df, tnx_df, on="Date", how="inner")
    df = pd.merge(df, btc_df, on="Date", how="inner")

    # Sort and set Date as index
    df.sort_values("Date", inplace=True)
    df.set_index("Date", inplace=True)

    return df

if __name__ == "__main__":
    # Quick test to confirm everything loads
    data = load_market_data()
    print(data.head())