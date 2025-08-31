# MARL-CX-4230

## 🧠 Multi-Agent Reinforcement Learning for Simulated Financial Markets

This project was developed for **CX 4230 – Computer Simulation (Spring 2025, Prof. Raphaël Pestourie)** at Georgia Tech. It applies **Multi-Agent Reinforcement Learning (MARL)** in a simulated environment to explore dynamic market behavior and agent-based strategies in trading **SPY (S&P 500 ETF)**, **Bitcoin (BTC)**, and **10-Year Treasury Bonds**.

The project integrates techniques from:

- **Dynamical Systems** and **Stability Analysis**
- **Markov Modeling and Cellular Automata**
- **Discrete-event Simulation and Reinforcement Learning**

---

## 📦 Project Structure

```
marl-crypto-market-simulation/
│
├── README.md               # Project documentation (you're here!)
├── requirements.txt        # Project dependencies
├── setup.py                # Installable Python package setup
│
├── src/
│   ├── environment.py      # Market simulation environment
│   ├── data_loader.py      # Data preprocessing pipeline
│   ├── training.py         # Training logic for RL agents
│   └── agents/
│       ├── baseline_agent.py     # Hardcoded 60/40 portfolio agent
│       ├── rl_agent.py           # PPO-style agent
│       ├── sac_agent.py          # SAC-style agent
|       └── market_maker_agent.py #Keeps 1/3 of port. value and provides liquidity
│
├── scripts/
│   ├── fetch_data.py       # Pulls historical financial data
│   └── run_simulation.py   # Runs live simulations and logs results
│
├── data/
│   ├── raw/                # Raw historical market data (Yahoo Finance)
│   └── processed/          # Cleaned feature sets for agents
│
└── results/
    ├── models/             # Saved trained agents
    ├── logs/               # TensorBoard or custom logs
    └── performance_metrics.json
```

---

## ⚙️ Setup Instructions

1. **Clone the repository:**

```bash
git clone https://github.gatech.edu/averzino3/MARL-CX-4230.git
cd MARL-CX-4230
```

2. **Set up your environment:**

```bash
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate       # Windows
pip install -r requirements.txt
pip install -e .
```

---

## 📉 Fetch Market Data

Pull historical price data for BTC, SPY, and Bonds:

```bash
python scripts/fetch_data.py
```

---

## 🧪 Train the RL Agents

The project supports three agent types:

1. **PPO (Proximal Policy Optimization)**
   - More stable training
   - Better for simpler environments
   - Default choice for beginners

```bash
# Train PPO agent with default settings
python -m src.training --algo ppo --timesteps 100000 --eval_freq 10000
```

2. **SAC (Soft Actor-Critic)**
   - Better for continuous action spaces
   - More sample efficient
   - Advanced exploration capabilities

```bash
# Train SAC agent with default settings
python -m src.training --algo sac --timesteps 100000 --eval_freq 10000
```

3. **Market Maker**
   - Maintains liquidity in the market
   - Reserves 1/3 of portfolio value as liquidity
   - Captures bid-ask spreads across assets

```bash
# Train Market Maker agent with default settings
python -m src.training --algo maker --timesteps 100000 --eval_freq 10000
```

### Training Parameters

- `--algo`: Choose between 'ppo', 'sac', or 'maker'
- `--timesteps`: Total number of training steps (default: 100000)
- `--eval_freq`: How often to evaluate the agent (default: 10000)

### Training Output

The training process will:
1. Create necessary directories automatically
2. Save the best model during training in `results/models/`
3. Log performance metrics in `results/logs/`
4. Apply risk constraints (max 30% position size per asset)
5. Provide progress updates during training

---

## 🎮 Run the Market Simulation

Compare baseline vs RL agent performance:

```bash
# Run simulation with PPO agent
python scripts/run_simulation.py --agent ppo

# Run simulation with SAC agent
python scripts/run_simulation.py --agent sac

# Run simulation with Market Maker agent
python scripts/run_simulation.py --agent maker

# Run simulation with baseline agent (60/40 portfolio)
python scripts/run_simulation.py --agent baseline
```

---

## 📈 Backtesting

Assess strategy robustness on unseen data:

```bash
# Backtest PPO agent
python scripts/backtest.py --agent ppo --data_path data/test_data.csv

# Backtest SAC agent
python scripts/backtest.py --agent sac --data_path data/test_data.csv

# Backtest Market Maker agent
python scripts/backtest.py --agent maker --data_path data/test_data.csv
```

---

## 📊 Performance Monitoring

1. **During Training**:
   - Check `results/logs` for evaluation metrics
   - Best models saved in `results/models`
   - Training progress displayed in terminal

2. **After Training**:
   - Performance metrics saved in `results/performance_metrics.json`
   - Includes: total return, Sharpe ratio, max drawdown, win rate
   - Compare different algorithms using `scripts/compare_agents.py`

---

## 🔭 Future Directions

- Integrate real-time price feeds (Alpaca, Polygon.io)
- Incorporate sentiment-based signals using NLP
- Compare MARL to traditional ODE-based financial models
- Add adversarial agents to simulate irrational markets
- Implement additional RL algorithms (TD3, A2C, etc.)
- Add multi-GPU training support

---

## 📚 References

- [OpenAI Baselines](https://github.com/openai/baselines)
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
- [Soft Actor-Critic Papers](https://arxiv.org/abs/1801.01290)
- [PPO Algorithm](https://arxiv.org/abs/1707.06347)

---

## 📝 License

MIT License
