import gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
from src.environment import MarketEnv

class SingleAgentWrapper(gym.Wrapper):
    """
    Wraps the MarketEnv to work with Stable-Baselines3 by handling the dictionary
    observation and action spaces.
    """
    def __init__(self, env: MarketEnv, agent_id: str = "train"):
        super().__init__(env)
        self.agent_id = agent_id
        # No need to modify action space as it's already Box(0, 1, (3,))
        # But we do need to expose the correct observation space
        self.observation_space = self.env.observation_space
    
    def reset(self):
        """Reset environment and return observation for our agent"""
        obs_dict = self.env.reset()
        return obs_dict[self.agent_id]
    
    def step(self, action):
        """Take a step with our agent's action and return results for our agent"""
        # Create action dict with our agent's action
        action_dict = {self.agent_id: action}
        
        # Step the environment with all actions
        obs_dict, rewards_dict, done, info = self.env.step(action_dict)
        
        # Return results for our agent
        return obs_dict[self.agent_id], rewards_dict[self.agent_id], done, info

def create_env_for_sb3(market_data, agent_id="train"):
    """
    Creates an environment compatible with Stable-Baselines3 training.
    
    Args:
        market_data: Historical market data
        agent_id: ID to use for the training agent
    
    Returns:
        A vectorized environment ready for SB3 training
    """
    # Create the multi-agent environment with just the training agent
    base_env = MarketEnv(market_data, agent_ids=[agent_id])
    
    # Wrap it for single-agent RL training
    env = SingleAgentWrapper(base_env, agent_id)
    
    # Vectorize for SB3
    return DummyVecEnv([lambda: env]) 