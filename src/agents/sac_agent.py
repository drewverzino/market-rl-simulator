import numpy as np
from stable_baselines3 import SAC

class SACAgent:
    def __init__(self, model_path=None, env=None):
        """Initialize SAC agent with either a pre-trained model or a new one"""
        if model_path:
            self.model = SAC.load(model_path)
        else:
            self.model = SAC('MlpPolicy', env,
                           learning_rate=3e-4,
                           buffer_size=1000000,
                           learning_starts=100,
                           batch_size=256,
                           tau=0.005,
                           gamma=0.99,
                           train_freq=1,
                           gradient_steps=1,
                           ent_coef='auto',
                           verbose=1)
        
        self.performance_history = []
    
    def get_action(self, observation, explore=True):
        """Get action from the agent"""
        action, _ = self.model.predict(observation, deterministic=not explore)
        return self._apply_risk_constraints(action)
    
    def _apply_risk_constraints(self, action):
        """Apply risk management constraints to actions"""
        max_position = 0.3  # Maximum 30% in any asset
        return np.clip(action, 0, max_position)
    
    def train(self, total_timesteps=10000):
        """Train the agent"""
        return self.model.learn(total_timesteps=total_timesteps)
    
    def save(self, path):
        """Save the model"""
        self.model.save(path)

    def get_performance_metrics(self):
        if not self.performance_history:
            return {}
            
        returns = np.array(self.performance_history)
        return {
            'total_return': returns.sum(),
            'sharpe_ratio': returns.mean() / returns.std() if returns.std() != 0 else 0,
            'max_drawdown': self._calculate_max_drawdown(returns),
            'win_rate': (returns > 0).mean()
        }
        
    def _calculate_max_drawdown(self, returns):
        cumulative = np.cumsum(returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = running_max - cumulative
        return np.max(drawdown) if len(drawdown) > 0 else 0 