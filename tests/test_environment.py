import pytest
import pandas as pd
import numpy as np
from src.environment import MarketEnv

@pytest.fixture
def market_data():
    """Create sample market data for testing."""
    return pd.DataFrame({
        'SPY': [100, 101, 102, 103, 104],
        'Bonds': [50, 50.5, 51, 51.5, 52],
        'BTC': [10000, 10100, 10200, 10300, 10400]
    })

@pytest.fixture
def env(market_data):
    """Create a market environment for testing."""
    return MarketEnv(market_data)

def test_init(env, market_data):
    """Test environment initialization."""
    assert env.market_data is market_data
    assert env.current_step == 0
    assert env.initial_cash == 100000
    assert env.portfolio == {'cash': 100000, 'SPY': 0, 'Bonds': 0, 'BTC': 0}
    
    # Check action and observation spaces
    assert env.action_space.shape == (3,)
    assert env.action_space.low.tolist() == [0, 0, 0]
    assert env.action_space.high.tolist() == [1, 1, 1]
    
    assert env.observation_space.shape == (6,)
    assert env.observation_space.low.tolist() == [0, 0, 0, 0, 0, 0]

def test_reset(env):
    """Test environment reset."""
    # Change environment state
    env.current_step = 3
    env.portfolio = {'cash': 90000, 'SPY': 10, 'Bonds': 20, 'BTC': 30}
    
    # Reset
    observation = env.reset()
    
    # Verify state has been reset
    assert env.current_step == 0
    assert env.portfolio == {'cash': 100000, 'SPY': 0, 'Bonds': 0, 'BTC': 0}
    assert isinstance(observation, np.ndarray)
    assert observation.shape == (6,)
    assert observation.dtype == np.float32

def test_get_observation(env):
    """Test _get_observation method."""
    observation = env._get_observation()
    
    # Calculate expected observation
    row = env.market_data.iloc[0]  # current_step is 0
    expected_prices = np.array([row['SPY'], row['Bonds'], row['BTC']])
    expected_holdings = np.array([env.portfolio['SPY'], env.portfolio['Bonds'], env.portfolio['BTC']])
    expected_obs = np.concatenate((expected_prices, expected_holdings)).astype(np.float32)
    
    assert np.array_equal(observation, expected_obs)
    assert observation.shape == (6,)
    assert observation.dtype == np.float32

def test_step_normalize_action(env, monkeypatch):
    """Test action normalization in the step method."""
    # Mock order_book.process_orders to avoid side effects
    monkeypatch.setattr(env.order_book, 'process_orders', lambda x: None)
    
    # Track normalized actions
    normalized_actions = []
    original_step = env.step