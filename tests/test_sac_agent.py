import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from src.agents.sac_agent import SACAgent

@pytest.fixture
def mock_sac():
    """Create a mock for the SAC model."""
    with patch('src.agents.sac_agent.SAC') as mock_sac:
        mock_model = MagicMock()
        mock_sac.load.return_value = mock_model
        mock_sac.return_value = mock_model
        
        # Configure predict method to return a sample action
        mock_model.predict.return_value = (np.array([0.1, 0.2, 0.5]), None)
        
        yield mock_sac, mock_model

@pytest.fixture
def mock_env():
    """Create a mock environment."""
    return MagicMock()

def test_init_with_model_path(mock_sac):
    """Test initialization with a pre-trained model."""
    mock_sac_class, mock_model = mock_sac
    agent = SACAgent(model_path="sac_market_env")
    mock_sac_class.load.assert_called_once_with("sac_market_env")
    assert agent.model == mock_model

def test_init_with_env(mock_sac, mock_env):
    """Test initialization with an environment (creates new model)."""
    mock_sac_class, mock_model = mock_sac
    agent = SACAgent(env=mock_env)
    mock_sac_class.assert_called_once()
    assert agent.model == mock_model
    assert len(agent.performance_history) == 0

def test_get_action_deterministic(mock_sac):
    """Test get_action method in deterministic mode."""
    mock_sac_class, mock_model = mock_sac
    agent = SACAgent(model_path="sac_market_env")
    
    observation = np.array([100, 50, 10000, 10, 20, 0])
    action = agent.get_action(observation, explore=False)
    
    # Verify predict was called with deterministic=True
    mock_model.predict.assert_called_once_with(observation, deterministic=True)

def test_get_action_exploration(mock_sac):
    """Test get_action method in exploration mode."""
    mock_sac_class, mock_model = mock_sac
    agent = SACAgent(model_path="sac_market_env")
    
    observation = np.array([100, 50, 10000, 10, 20, 0])
    action = agent.get_action(observation, explore=True)
    
    # Verify predict was called with deterministic=False
    mock_model.predict.assert_called_once_with(observation, deterministic=False)

def test_risk_constraints():
    """Test that risk constraints are applied correctly."""
    with patch('src.agents.sac_agent.SAC'):
        agent = SACAgent(model_path="mock_path")
        
        # Test that actions exceeding max_position are clipped
        large_action = np.array([0.4, 0.5, 0.6])
        constrained_action = agent._apply_risk_constraints(large_action)
        expected_result = np.array([0.3, 0.3, 0.3])  # Clipped to max_position (0.3)
        np.testing.assert_array_equal(constrained_action, expected_result)
        
        # Test that actions within limits are unchanged
        small_action = np.array([0.1, 0.2, 0.25])
        constrained_action = agent._apply_risk_constraints(small_action)
        np.testing.assert_array_equal(constrained_action, small_action)

def test_train(mock_sac):
    """Test training method."""
    mock_sac_class, mock_model = mock_sac
    agent = SACAgent(model_path="sac_market_env")
    
    agent.train(total_timesteps=5000)
    mock_model.learn.assert_called_once_with(total_timesteps=5000)

def test_save(mock_sac):
    """Test save method."""
    mock_sac_class, mock_model = mock_sac
    agent = SACAgent(model_path="sac_market_env")
    
    agent.save("new_path")
    mock_model.save.assert_called_once_with("new_path")

def test_performance_metrics_empty():
    """Test performance metrics when no history exists."""
    with patch('src.agents.sac_agent.SAC'):
        agent = SACAgent(model_path="mock_path")
        metrics = agent.get_performance_metrics()
        assert metrics == {}

def test_performance_metrics():
    """Test performance metrics calculation."""
    with patch('src.agents.sac_agent.SAC'):
        agent = SACAgent(model_path="mock_path")
        
        # Add some sample returns
        agent.performance_history = [0.01, -0.005, 0.02, 0.015, -0.01]
        
        metrics = agent.get_performance_metrics()
        
        assert 'total_return' in metrics
        assert 'sharpe_ratio' in metrics
        assert 'max_drawdown' in metrics
        assert 'win_rate' in metrics
        
        # Test specific values
        assert metrics['total_return'] == pytest.approx(0.03)
        assert metrics['win_rate'] == pytest.approx(0.6)  # 3 out of 5 returns are positive

def test_calculate_max_drawdown():
    """Test max drawdown calculation."""
    with patch('src.agents.sac_agent.SAC'):
        agent = SACAgent(model_path="mock_path")
        
        # Test case: rising then falling sequence
        returns = np.array([0.01, 0.02, 0.03, -0.05, -0.04])
        max_dd = agent._calculate_max_drawdown(returns)
        assert max_dd > 0
        
        # Test case: empty sequence
        assert agent._calculate_max_drawdown(np.array([])) == 0 