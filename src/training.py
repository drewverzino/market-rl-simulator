import os
import sys
import pandas as pd
from stable_baselines3 import PPO, SAC
from gym.envs.registration import register
from stable_baselines3.common.callbacks import EvalCallback

# Ensure the project root is on sys.path so we can import modules from src
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.env_wrapper import create_env_for_sb3
from scripts.data_loader import load_market_data

# Register the environment if needed
try:
    # Use a unique id for our environment
    register(
        id='MarketEnv-v0',
        entry_point='src.environment:MarketEnv',
        max_episode_steps=1000,
    )
except Exception as e:
    print("Environment already registered, continuing...")

def create_env(data_dir='data/raw'):
    """Create and return the market environment wrapped for SB3"""
    data = load_market_data(data_dir=data_dir)
    return create_env_for_sb3(data, agent_id="train")

def train_agent(algo='ppo', total_timesteps=100000, eval_freq=10000):
    """
    Train an agent using specified algorithm
    
    Args:
        algo (str): Algorithm to use ('ppo' or 'sac')
        total_timesteps (int): Total timesteps to train for
        eval_freq (int): Frequency of evaluation
    """
    # Create environment - no need to wrap in DummyVecEnv as our wrapper already does this
    env = create_env()
    
    # Create eval environment 
    eval_env = create_env()
    
    # Setup callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./results/models/',
        log_path='./results/logs/',
        eval_freq=eval_freq,
        deterministic=True,
        render=False
    )
    
    # Create and train the agent
    if algo.lower() == 'ppo':
        model = PPO('MlpPolicy', env,
                   learning_rate=3e-4,
                   n_steps=2048,
                   batch_size=64,
                   n_epochs=10,
                   gamma=0.99,
                   gae_lambda=0.95,
                   clip_range=0.2,
                   verbose=1)
        save_path = './results/models/ppo_market_env'
    
    elif algo.lower() == 'sac':
        model = SAC('MlpPolicy', env,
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
        save_path = './results/models/sac_market_env'
    else:
        raise ValueError(f"Unknown algorithm: {algo}")
    
    # Train the agent
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)
    
    # Save the final model
    model.save(save_path)
    print(f"Training completed. Model saved to {save_path}")
    return model

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--algo', type=str, default='ppo', choices=['ppo', 'sac'],
                       help='Algorithm to use (ppo or sac)')
    parser.add_argument('--timesteps', type=int, default=100000,
                       help='Total timesteps to train for')
    parser.add_argument('--eval_freq', type=int, default=10000,
                       help='Evaluation frequency')
    
    args = parser.parse_args()
    train_agent(args.algo, args.timesteps, args.eval_freq)