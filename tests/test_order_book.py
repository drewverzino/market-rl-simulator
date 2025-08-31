import pytest
import numpy as np

from src.order_book import OrderBook

@pytest.fixture
def order_book():
    """Create a fresh OrderBook instance for each test."""
    return OrderBook()

def test_init(order_book):
    """Test the initialization of the OrderBook."""
    assert order_book.bids == []
    assert order_book.asks == []
    assert order_book.lambda_arrival == 0.1
    assert order_book.mu_cancellation == 0.05

def test_reset(order_book):
    """Test the reset method."""
    # Add some orders first
    order_book.bids = [(100, 10)]
    order_book.asks = [(101, 5)]
    
    # Reset the order book
    order_book.reset()
    
    # Check that it's properly reset
    assert order_book.bids == []
    assert order_book.asks == []
    assert order_book.lambda_arrival == 0.1
    assert order_book.mu_cancellation == 0.05

def test_add_bid_order(order_book):
    """Test adding bid orders."""
    order_book.add_order('bid', 100, 10)
    assert order_book.bids == [(100, 10)]
    
    # Add another bid with higher price (should be first)
    order_book.add_order('bid', 101, 5)
    assert order_book.bids == [(101, 5), (100, 10)]
    
    # Add another bid with lower price (should be last)
    order_book.add_order('bid', 99, 7)
    assert order_book.bids == [(101, 5), (100, 10), (99, 7)]

def test_add_ask_order(order_book):
    """Test adding ask orders."""
    order_book.add_order('ask', 100, 10)
    assert order_book.asks == [(100, 10)]
    
    # Add another ask with lower price (should be first)
    order_book.add_order('ask', 99, 5)
    assert order_book.asks == [(99, 5), (100, 10)]
    
    # Add another ask with higher price (should be last)
    order_book.add_order('ask', 101, 7)
    assert order_book.asks == [(99, 5), (100, 10), (101, 7)]

def test_no_match_orders(order_book):
    """Test match_orders when there are no matches."""
    order_book.add_order('bid', 99, 10)
    order_book.add_order('ask', 100, 10)
    
    # Should be no matches as bid price < ask price
    order_book.match_orders()
    assert order_book.bids == [(99, 10)]
    assert order_book.asks == [(100, 10)]

def test_single_match_orders_same_quantity(order_book):
    """Test match_orders with a single match and same quantities."""
    order_book.add_order('bid', 100, 10)
    order_book.add_order('ask', 100, 10)
    
    # Should match and clear both orders
    order_book.match_orders()
    assert order_book.bids == []
    assert order_book.asks == []

def test_single_match_orders_bid_larger(order_book):
    """Test match_orders with a single match where bid quantity > ask quantity."""
    order_book.add_order('bid', 100, 15)
    order_book.add_order('ask', 100, 10)
    
    # Should match and leave part of bid unfilled
    order_book.match_orders()
    assert order_book.bids == [(100, 5)]
    assert order_book.asks == []

def test_single_match_orders_ask_larger(order_book):
    """Test match_orders with a single match where ask quantity > bid quantity."""
    order_book.add_order('bid', 100, 10)
    order_book.add_order('ask', 100, 15)
    
    # Should match and leave part of ask unfilled
    order_book.match_orders()
    assert order_book.bids == []
    assert order_book.asks == [(100, 5)]

def test_multiple_match_orders(order_book):
    """Test match_orders with multiple matches."""
    # Add several orders
    order_book.add_order('bid', 102, 5)
    order_book.add_order('bid', 101, 10)
    order_book.add_order('bid', 100, 15)
    
    order_book.add_order('ask', 99, 7)
    order_book.add_order('ask', 100, 8)
    order_book.add_order('ask', 101, 9)
    
    # Should match multiple orders
    order_book.match_orders()
    
    # Expected state after matching:
    assert order_book.bids == [(100, 15)]  # Only the 100 bid is left
    assert order_book.asks == [(101, 9)]   # Only the 101 ask is left

def test_process_orders(order_book, monkeypatch):
    """Test process_orders method with mocked random values."""
    # Mock random.uniform to return consistent values
    def mock_uniform(low, high):
        if low == 99 and high == 101:
            return 100  # price for both bid and ask
        else:
            return 5  # quantity for both bid and ask
    
    monkeypatch.setattr(np.random, 'uniform', mock_uniform)
    
    # Call process_orders
    order_book.process_orders(None)  # Action is not used in the implementation
    
    # With both bid and ask at price 100 and quantity 5, they should fully match
    assert order_book.bids == []
    assert order_book.asks == []