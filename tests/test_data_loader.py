import pytest
import pandas as pd
from scripts.data_loader import load_market_data

@pytest.fixture
def mock_data_dir(tmp_path):
    """Create a temporary directory with mock CSVs for testing."""
    # Create the directory structure
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True)
    
    # Create test data
    dates = ["2023-01-01", "2023-01-02", "2023-01-03"]
    
    # Create and save the test CSVs
    spy_data = pd.DataFrame({
        "Date": dates,
        "Close": [100.0, 101.0, 102.0],
        "Extra": [1, 2, 3]  # Extra column to verify we only use Date and Close
    })
    spy_data.to_csv(data_dir / "SPY.csv", index=False)
    
    tnx_data = pd.DataFrame({
        "Date": dates,
        "Close": [3.0, 3.1, 3.2],
    })
    tnx_data.to_csv(data_dir / "TNX.csv", index=False)
    
    btc_data = pd.DataFrame({
        "Date": dates,
        "Close": [20000.0, 21000.0, 22000.0],
    })
    btc_data.to_csv(data_dir / "BTC-USD.csv", index=False)
    
    # Return the directory and expected result
    expected_df = pd.DataFrame({
        "Date": pd.to_datetime(dates),
        "SPY": [100.0, 101.0, 102.0],
        "Bonds": [3.0, 3.1, 3.2],
        "BTC": [20000.0, 21000.0, 22000.0]
    })
    expected_df.set_index("Date", inplace=True)
    
    return {
        "data_dir": str(data_dir),
        "expected_df": expected_df
    }

@pytest.fixture
def mock_data_dir_different_dates(tmp_path):
    """Create mock CSVs with different date ranges."""
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True)
    
    # SPY: 3 days
    spy_data = pd.DataFrame({
        "Date": ["2023-01-01", "2023-01-02", "2023-01-03"],
        "Close": [100.0, 101.0, 102.0],
    })
    spy_data.to_csv(data_dir / "SPY.csv", index=False)
    
    # TNX: 4 days
    tnx_data = pd.DataFrame({
        "Date": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"],
        "Close": [3.0, 3.1, 3.2, 3.3],
    })
    tnx_data.to_csv(data_dir / "TNX.csv", index=False)
    
    # BTC: 3 days, but one different
    btc_data = pd.DataFrame({
        "Date": ["2023-01-01", "2023-01-02", "2023-01-04"],
        "Close": [20000.0, 21000.0, 22000.0],
    })
    btc_data.to_csv(data_dir / "BTC-USD.csv", index=False)
    
    # Expected result after inner join: only dates common to all three
    expected_df = pd.DataFrame({
        "Date": pd.to_datetime(["2023-01-01", "2023-01-02"]),
        "SPY": [100.0, 101.0],
        "Bonds": [3.0, 3.1],
        "BTC": [20000.0, 21000.0]
    })
    expected_df.set_index("Date", inplace=True)
    
    return {
        "data_dir": str(data_dir),
        "expected_df": expected_df
    }

def test_load_market_data_basic(mock_data_dir):
    """Test that load_market_data correctly loads and formats data."""
    result = load_market_data(mock_data_dir["data_dir"])
    
    # Check the result
    pd.testing.assert_frame_equal(result, mock_data_dir["expected_df"])
    
    # Additional checks
    assert list(result.columns) == ["SPY", "Bonds", "BTC"]
    assert result.index.name == "Date"
    assert result.shape == (3, 3)  # 3 rows, 3 columns

def test_load_market_data_inner_join(mock_data_dir_different_dates):
    """Test that load_market_data correctly performs an inner join."""
    result = load_market_data(mock_data_dir_different_dates["data_dir"])
    
    # Check the result
    pd.testing.assert_frame_equal(result, mock_data_dir_different_dates["expected_df"])
    
    # Ensure we only have the common dates
    assert result.shape[0] == 2  # Only 2 dates are common across all files

def test_load_market_data_file_not_found(tmp_path):
    """Test that load_market_data raises an error when files are missing."""
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True)
    
    # Create only one of the required files
    spy_data = pd.DataFrame({
        "Date": ["2023-01-01", "2023-01-02"],
        "Close": [100.0, 101.0],
    })
    spy_data.to_csv(data_dir / "SPY.csv", index=False)
    
    # Function should raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_market_data(str(data_dir))

def test_load_market_data_missing_column(tmp_path):
    """Test that load_market_data handles missing required columns."""
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True)
    
    # Create files but one is missing the 'Close' column
    spy_data = pd.DataFrame({
        "Date": ["2023-01-01", "2023-01-02"],
        "NotClose": [100.0, 101.0],  # Wrong column name
    })
    spy_data.to_csv(data_dir / "SPY.csv", index=False)
    
    tnx_data = pd.DataFrame({
        "Date": ["2023-01-01", "2023-01-02"],
        "Close": [3.0, 3.1],
    })
    tnx_data.to_csv(data_dir / "TNX.csv", index=False)
    
    btc_data = pd.DataFrame({
        "Date": ["2023-01-01", "2023-01-02"],
        "Close": [20000.0, 21000.0],
    })
    btc_data.to_csv(data_dir / "BTC-USD.csv", index=False)
    
    # Function should raise KeyError
    with pytest.raises(KeyError):
        load_market_data(str(data_dir))