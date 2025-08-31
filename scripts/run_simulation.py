import os, sys, numpy as np, pandas as pd, datetime as dt
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from scripts.data_loader import load_market_data
from src.environment import MarketEnv
from src.agents.baseline_agent import BaselineAgent
from src.agents.rl_agent import RLAgent
from src.agents.market_maker_agent import MarketMakerAgent
from src.agents.sac_agent import SACAgent

def sharpe_ratio(values: list[float], risk_free: float = 0.0) -> float:
    """
    Annualised Sharpe ratio from a list of daily portfolio values.
    """
    if len(values) < 2:
        return 0.0
    v = np.asarray(values, dtype=np.float64)
    rets = np.diff(v) / v[:-1]
    if rets.std() == 0:
        return 0.0
    return (rets.mean() - risk_free) / rets.std() * np.sqrt(252)

def annualised_return(values: list[float], steps_per_year: int = 252) -> float:
    if len(values) < 2:
        return 0.0
    years = len(values) / steps_per_year
    return (values[-1] / values[0]) ** (1 / years) - 1


def main():
    data = load_market_data(os.path.join("data", "raw"))

    agent_ids = ["baseline", "rl", "maker", "sac"]
    env = MarketEnv(
        data,
        agent_ids,
        initial_cash=100_000,
        inventory_init={"maker": {"SPY": 100, "Bonds": 100, "BTC": 100}},
        gbm_sigma={"SPY": 0.012, "Bonds": 0.004, "BTC": 0.03},
    )

    agents = {
        "baseline": BaselineAgent(),
        "rl": RLAgent(model_path="ppo_market_env"),
        "maker": MarketMakerAgent(),
        "sac": SACAgent(model_path="results/models/sac_market_env"),
    }

    # store portfolio values per step
    history = {aid: [] for aid in agent_ids}

    obs, done, step = env.reset(), False, 0
    while not done:
        actions = {aid: agents[aid].get_action(obs[aid]) for aid in agent_ids}
        obs, rewards, done, _ = env.step(actions)

        for aid in agent_ids:
            history[aid].append(rewards[aid])

        if step % 100 == 0 or done:
            print(f"\nStep {step}")
            for aid in agent_ids:
                print(f"  {aid:<8} value: ${rewards[aid]:,.2f}")
        step += 1


    metrics = []
    for aid, vals in history.items():
        metrics.append(
            dict(
                agent=aid,
                final_value=vals[-1],
                total_return=vals[-1] / vals[0] - 1,
                annual_return=annualised_return(vals),
                sharpe=sharpe_ratio(vals),
            )
        )

    # ── save artefacts ───────────────────────────────────────────────
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(os.path.join(PROJECT_ROOT, "results", "history"), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "results", "summary"), exist_ok=True)

    # per‑step portfolio values
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(
        os.path.join(PROJECT_ROOT, "results", "history", f"run_{timestamp}.csv"),
        index_label="step",
    )

    # summary metrics
    summary_df = pd.DataFrame(metrics)
    summary_path = os.path.join(
        PROJECT_ROOT, "results", "summary", f"run_{timestamp}.csv"
    )
    summary_df.to_csv(summary_path, index=False)

    # ── console report ───────────────────────────────────────────────
    print("\n=== Final Performance ===")
    for m in metrics:
        print(
            f"{m['agent']:<8} Final: ${m['final_value']:,.2f} | "
            f"TotRet: {m['total_return']:.2%} | "
            f"AnnRet: {m['annual_return']:.2%} | "
            f"Sharpe: {m['sharpe']:.2f}"
        )
    print(f"\nSaved summary → {summary_path}")


if __name__ == "__main__":
    main()