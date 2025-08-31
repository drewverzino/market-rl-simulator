"""
RL agent wrapper – loads a Stable‑Baselines3 model and returns deterministic actions.
"""

import numpy as np
from stable_baselines3 import PPO

class RLAgent:
    def __init__(self, model_path="ppo_market_env"):
        self.model = PPO.load(model_path)  # loads ppo_market_env.zip automatically

    def get_action(self, observation: np.ndarray):
        action, _ = self.model.predict(observation, deterministic=True)
        return action