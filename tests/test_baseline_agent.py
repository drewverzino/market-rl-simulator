import pytest
from src.agents.baseline_agent import BaselineAgent

@pytest.fixture
def baseline_agent():
    """Create a fresh BaselineAgent instance for each test."""
    return BaselineAgent()

def test_init(baseline_agent):
    """Test that BaselineAgent initializes with the correct target allocation."""
    assert baseline_agent.target_allocation['SPY'] == 0.6
    assert baseline_agent.target_allocation['Bonds'] == 0.4
    assert baseline_agent.target_allocation['BTC'] == 0.0

def test_get_action(baseline_agent):
    """Test that get_action returns the target allocation."""
    observation = [100, 50, 10000, 10, 20, 0]  # Sample prices and holdings
    action = baseline_agent.get_action(observation)
    assert action == [0.6, 0.4, 0.0]

def test_get_action_ignores_input(baseline_agent):
    """Test that get_action returns the same values regardless of input."""
    # Test with different observations
    observation1 = [100, 50, 10000, 10, 20, 0]
    observation2 = [200, 25, 20000, 5, 10, 2]
    observation3 = [0, 0, 0, 1000, 1000, 1000]
    
    action1 = baseline_agent.get_action(observation1)
    action2 = baseline_agent.get_action(observation2)
    action3 = baseline_agent.get_action(observation3)
    
    # All actions should be identical
    assert action1 == action2 == action3 == [0.6, 0.4, 0.0]