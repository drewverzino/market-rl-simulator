"""
scripts/evaluation.py
─────────────────────
Visualise and compare run summaries produced by run_simulation.py.

• Default: latest run in results/summary/
• --all  : process every run found

Generates and saves:
    results/plots/<run>_equity.png
    results/plots/<run>_sharpe.png
    results/plots/<run>_annual_return.png
    results/plots/<run>_total_return.png
"""

from __future__ import annotations
import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SUMMARY_DIR = os.path.join(PROJECT_ROOT, "results", "summary")
HIST_DIR    = os.path.join(PROJECT_ROOT, "results", "history")
PLOT_DIR    = os.path.join(PROJECT_ROOT, "results", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)


def _most_recent(pattern: str) -> str:
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No files match {pattern}")
    return sorted(files)[-1]


def _load_runs(all_runs: bool) -> list[str]:
    pattern = os.path.join(SUMMARY_DIR, "run_*.csv")
    if all_runs:
        return sorted(glob.glob(pattern))
    return [_most_recent(pattern)]


def _plot_equity(hist_path: str, run_tag: str):
    df = pd.read_csv(hist_path, index_col="step")
    fig, ax = plt.subplots(figsize=(8, 4))
    df.plot(ax=ax)
    ax.set_title(f"Portfolio Value Over Time – {run_tag}")
    ax.set_xlabel("Step")
    ax.set_ylabel("Value ($)")
    ax.legend(title="Agent")
    fname = os.path.join(PLOT_DIR, f"{run_tag}_equity.png")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"Saved equity curve → {fname}")


def _plot_sharpe(sum_df: pd.DataFrame, run_tag: str):
    fig, ax = plt.subplots(figsize=(6, 4))
    data = sum_df.set_index("agent")["sharpe"]
    data.plot(kind="bar", ax=ax)
    ax.set_title(f"Sharpe Ratio – {run_tag}")
    ax.set_ylabel("Sharpe")
    ax.set_xlabel("Agent")
    fname = os.path.join(PLOT_DIR, f"{run_tag}_sharpe.png")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"Saved Sharpe ratio plot → {fname}")


def _plot_annual_return(sum_df: pd.DataFrame, run_tag: str):
    fig, ax = plt.subplots(figsize=(6, 4))
    data = sum_df.set_index("agent")["annual_return"]  # already in %
    data.plot(kind="bar", ax=ax)
    ax.set_title(f"Annualised Return (%) – {run_tag}")
    ax.set_ylabel("Annual Return (%)")
    ax.set_xlabel("Agent")
    fname = os.path.join(PLOT_DIR, f"{run_tag}_annual_return.png")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"Saved annual return plot → {fname}")


def _plot_total_return(sum_df: pd.DataFrame, run_tag: str):
    fig, ax = plt.subplots(figsize=(6, 4))
    data = sum_df.set_index("agent")["total_return"]  # already in %
    data.plot(kind="bar", ax=ax)
    ax.set_title(f"Total Return (%) – {run_tag}")
    ax.set_ylabel("Total Return (%)")
    ax.set_xlabel("Agent")
    fname = os.path.join(PLOT_DIR, f"{run_tag}_total_return.png")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"Saved total return plot → {fname}")


def main(show_all: bool):
    run_files = _load_runs(show_all)

    for summary_path in run_files:
        run_tag = os.path.splitext(os.path.basename(summary_path))[0]
        hist_path = os.path.join(HIST_DIR, f"{run_tag}.csv")
        if not os.path.exists(hist_path):
            print(f"Warning: history CSV not found for {run_tag}, skipping plots.")
            continue

        # Load summary and convert returns to percentages
        sum_df = pd.read_csv(summary_path)
        sum_df["annual_return"] = 100 * sum_df["annual_return"]
        sum_df["total_return"]   = 100 * sum_df["total_return"]

        # Console output
        print(f"\n{run_tag}")
        print(
            sum_df[["agent", "final_value", "total_return", "annual_return", "sharpe"]]
            .to_string(index=False, formatters={"final_value": "{:,.2f}".format})
        )

        # Generate and save plots
        _plot_equity(hist_path, run_tag)
        _plot_sharpe(sum_df, run_tag)
        _plot_annual_return(sum_df, run_tag)
        _plot_total_return(sum_df, run_tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="process all runs")
    args = parser.parse_args()
    main(show_all=args.all)