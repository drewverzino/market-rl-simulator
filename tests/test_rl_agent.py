import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from src.agents.rl_agent import RLAgent

@pytest.fixture
def mock_sac():
    """Create a mock for the SAC model."""
    with patch('src.agents.rl_agent.SAC') as mock_sac:
        mock_model = MagicMock()
        mock_sac.load.return_value = mock_model
        
        # Configure predict method to return a sample action
        mock_model.predict.return_value = (np.array([0.3, 0.3, 0.4]), None)
        
        yield mock_sac

@pytest.fixture
def mock_ppo():
    """Create a mock for the PPO model."""
    with patch('src.agents.rl_agent.PPO') as mock_ppo:
        mock_model = MagicMock()
        mock_ppo.load.return_value = mock_model
        
        # Configure predict method to return a sample action
        mock_model.predict.return_value = (np.array([0.5, 0.2, 0.3]), None)
        
        yield mock_ppo

def test_init_sac(mock_sac):
    """Test that RLAgent initializes with SAC model when path contains 'sac'."""
    agent = RLAgent(model_path="sac_market_env")
    mock_sac.load.assert_called_once_with("sac_market_env")

def test_init_ppo(mock_ppo):
    """Test that RLAgent initializes with PPO model by default."""
    agent = RLAgent(model_path="ppo_market_env")
    mock_ppo.load.assert_called_once_with("ppo_market_env")

def test_get_action_sac(mock_sac):
    """Test that get_action returns the prediction from SAC model."""
    agent = RLAgent(model_path="sac_market_env")
    
    observation = np.array([100, 50, 10000, 10, 20, 0])  # Sample observation
    action = agent.get_action(observation)
    
    # Verify that predict was called with the observation
    agent.model.predict.assert_called_once_with(observation, deterministic=True)
    
    # Verify that the returned action matches what the model returned
    np.testing.assert_array_equal(action, np.array([0.3, 0.3, 0.4]))

def test_get_action_ppo(mock_ppo):
    """Test that get_action returns the prediction from PPO model."""
    agent = RLAgent(model_path="ppo_market_env")
    
    observation = np.array([100, 50, 10000, 10, 20, 0])  # Sample observation
    action = agent.get_action(observation)
    
    # Verify that predict was called with the observation
    agent.model.predict.assert_called_once_with(observation, deterministic=True)
    
    # Verify that the returned action matches what the model returned
    np.testing.assert_array_equal(action, np.array([0.5, 0.2, 0.3])) 