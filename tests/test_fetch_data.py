import pytest
import pandas as pd
from pathlib import Path
from scripts.fetch_data import YahooDataFetcher

@pytest.fixture
def sample_date_range():
    """Fixture providing a sample date range for testing."""
    return (
        pd.Timestamp(year=2022, month=1, day=1),
        pd.Timestamp(year=2022, month=1, day=10)
    )

@pytest.fixture
def sample_tickers():
    """Fixture providing a sample list of tickers."""
    return ["AAPL", "SPY", "BTC-USD"]

@pytest.fixture
def mock_df():
    """Fixture providing a mock DataFrame similar to what yfinance would return."""
    index = pd.DatetimeIndex(['2022-01-01', '2022-01-02'], name='Date')
    data = {
        'Adj Close': [150.0, 155.0],
        'High': [152.0, 158.0],
        'Low': [148.0, 153.0],
        'Open': [149.0, 154.0],
        'Volume': [10000, 12000]
    }
    return pd.DataFrame(data, index=index)

@pytest.fixture
def temp_data_dir(tmp_path):
    """Create a temporary directory for test data files."""
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True)
    return data_dir

def test_init(sample_tickers, sample_date_range):
    """Test the initialization of the YahooDataFetcher class."""
    date_start, date_end = sample_date_range
    custom_dir = Path("./custom/path")
    
    # Test with default parameters
    fetcher1 = YahooDataFetcher(sample_tickers, date_start, date_end)
    assert fetcher1.tickers == sample_tickers
    assert fetcher1.date_start == date_start
    assert fetcher1.date_end == date_end
    assert fetcher1.interval == "1d"
    assert fetcher1.base_dir == Path("./data/raw")
    assert fetcher1.data == {}
    
    # Test with custom parameters
    fetcher2 = YahooDataFetcher(
        sample_tickers, 
        date_start, 
        date_end, 
        interval="1h", 
        base_dir=custom_dir
    )
    assert fetcher2.interval == "1h"
    assert fetcher2.base_dir == custom_dir

def test_ticker_to_path(sample_tickers, sample_date_range):
    """Test the _ticker_to_path method."""
    date_start, date_end = sample_date_range
    fetcher = YahooDataFetcher(sample_tickers, date_start, date_end)
    
    # Test normal ticker
    assert fetcher._ticker_to_path("AAPL") == Path("./data/raw/AAPL.csv")
    
    # Test ticker with caret (^)
    assert fetcher._ticker_to_path("SPY") == Path("./data/raw/SPY.csv")
    
    # Test ticker with hyphen
    assert fetcher._ticker_to_path("BTC-USD") == Path("./data/raw/BTC-USD.csv")

def test_get_data_yf_ticker(mocker, mock_df, sample_tickers, sample_date_range):
    """Test the _get_data_yf_ticker method."""
    # Use mocker.patch instead of @patch decorator
    mock_download = mocker.patch("yfinance.download")
    mock_download.return_value = mock_df
    
    date_start, date_end = sample_date_range
    fetcher = YahooDataFetcher(sample_tickers, date_start, date_end)
    result = fetcher._get_data_yf_ticker("AAPL")
    
    # The rest of the test remains the same
    mock_download.assert_called_once_with(
        tickers="AAPL",
        interval=fetcher.interval,
        start=date_start,
        end=date_end
    )
    
    assert result.index.name == "Date"
    assert list(result.columns) == ["Close", "High", "Low", "Open", "Volume"]
    assert result.shape == mock_df.shape

def test_fetch(mocker, mock_df, sample_tickers, sample_date_range, temp_data_dir):
    """Test the fetch method."""
    date_start, date_end = sample_date_range
    mock_download = mocker.patch("yfinance.download")
    mock_download.return_value = mock_df
    
    fetcher = YahooDataFetcher(sample_tickers, date_start, date_end, base_dir=temp_data_dir)
    
    # Use mocker.patch.object instead of patch.object
    mock_to_csv = mocker.patch.object(pd.DataFrame, 'to_csv')
    result = fetcher.fetch()
    
    # Check that yfinance.download was called for each ticker
    assert mock_download.call_count == len(sample_tickers)
    
    # Check that to_csv was called for each ticker
    assert mock_to_csv.call_count == len(sample_tickers)
    
    # Check that data dictionary contains all tickers
    assert set(result.keys()) == set(sample_tickers)
    
    # Check the structure of the returned data
    for ticker in sample_tickers:
        assert ticker in result
        assert isinstance(result[ticker], pd.DataFrame)
        assert list(result[ticker].columns) == ["Close", "High", "Low", "Open", "Volume"]

def test_fetch_with_file_writing(mocker, mock_df, sample_tickers, sample_date_range, temp_data_dir):
    """Test that fetch actually writes files to disk."""
    mock_download = mocker.patch("yfinance.download")
    date_start, date_end = sample_date_range
    mock_download.return_value = mock_df
    
    fetcher = YahooDataFetcher(sample_tickers, date_start, date_end, base_dir=temp_data_dir)
    result = fetcher.fetch()
    
    # Check that files were actually created
    for ticker in sample_tickers:
        expected_path = temp_data_dir / f"{ticker.replace('^', '')}.csv"
        assert expected_path.exists()

def test_fetch_nonexistent_ticker(mocker, sample_date_range, temp_data_dir):
    """Test behavior with a non-existent ticker symbol."""
    mock_download = mocker.patch("yfinance.download")
    date_start, date_end = sample_date_range
    
    # Mock yfinance to return empty DataFrame for non-existent ticker
    mock_download.return_value = pd.DataFrame()
    
    non_existent_tickers = ["NONEXIST"]
    fetcher = YahooDataFetcher(non_existent_tickers, date_start, date_end, base_dir=temp_data_dir)
    result = fetcher.fetch()
    
    # Check that the ticker is in the result but with empty DataFrame
    assert non_existent_tickers[0] in result
    assert result[non_existent_tickers[0]].empty
    
    # Verify that an empty file was created
    expected_path = temp_data_dir / f"{non_existent_tickers[0]}.csv"
    assert expected_path.exists()
    df_read = pd.read_csv(expected_path)
    assert df_read.empty or df_read.shape[1] == 0

def test_fetch_mixed_valid_invalid_tickers(mocker, mock_df, sample_date_range, temp_data_dir):
    """Test fetching a mix of valid and invalid tickers."""
    mock_download = mocker.patch("yfinance.download")
    date_start, date_end = sample_date_range
    
    # Define the mixed tickers
    valid_ticker = "AAPL"
    invalid_ticker = "INVALID"
    tickers = [valid_ticker, invalid_ticker]
    
    # Configure mock to return different values based on ticker
    def mock_download_side_effect(tickers, **kwargs):
        if tickers == valid_ticker:
            return mock_df
        return pd.DataFrame()
    
    mock_download.side_effect = mock_download_side_effect
    
    fetcher = YahooDataFetcher(tickers, date_start, date_end, base_dir=temp_data_dir)
    result = fetcher.fetch()
    
    # Check results
    assert valid_ticker in result
    assert not result[valid_ticker].empty
    assert invalid_ticker in result
    assert result[invalid_ticker].empty
    
    # Verify both files were created
    valid_path = temp_data_dir / f"{valid_ticker}.csv"
    invalid_path = temp_data_dir / f"{invalid_ticker}.csv"
    assert valid_path.exists()
    assert invalid_path.exists()
    assert not pd.read_csv(valid_path).empty
    df_read_invalid = pd.read_csv(invalid_path)
    assert df_read_invalid.empty or df_read_invalid.shape[1] == 0

def test_fetch_with_exception(mocker, sample_date_range, temp_data_dir):
    """Test behavior when yfinance raises an exception."""
    mock_download = mocker.patch("yfinance.download")
    date_start, date_end = sample_date_range
    
    # Configure mock to raise an exception
    mock_download.side_effect = Exception("API error")
    
    error_ticker = "ERROR"
    fetcher = YahooDataFetcher([error_ticker], date_start, date_end, base_dir=temp_data_dir)
    
    # Test that the exception propagates
    with pytest.raises(Exception, match="API error"):
        fetcher.fetch()
    
    # File should not exist since an exception occurred
    expected_path = temp_data_dir / f"{error_ticker}.csv"
    assert not expected_path.exists()