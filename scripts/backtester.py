import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _results_paths():
    root = _project_root()
    results_dir = os.path.join(root, "results")
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    return results_dir, plots_dir

def plot_cumulative_returns(cumulative_returns: pd.DataFrame) -> str:
    _, plots_dir = _results_paths()
    save_path = os.path.join(plots_dir, "cumulative_returns.png")

    plt.figure(figsize=(12, 6))
    plt.plot(
        cumulative_returns.index,
        cumulative_returns["Strategy"],
        label="Stock Picking (Top 20)",
        linewidth=2
    )
    plt.plot(
        cumulative_returns.index,
        cumulative_returns["Benchmark"],
        label="S&P 500",
        linewidth=2,
        linestyle="--"
    )

    plt.title("Cumulative Returns: Stock Picking vs S&P 500")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return (Growth of $1)")
    plt.grid(True)
    plt.legend()

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"✅ Plot saved to: {save_path}")
    return save_path

def run_backtest(prices_signals: pd.DataFrame, sp500_pre: pd.DataFrame) -> pd.DataFrame:
    """
    Run backtest for Stock Picking strategy vs S&P 500 benchmark.

    Parameters
    ----------
    prices_signals : DataFrame
        Output of create_signal()
        index: (Date, Ticker)
        must contain:
            - signal (bool)
            - monthly_future_return (float)

    sp500_pre : DataFrame
        Output of preprocess_sp500()
        index: Date
        columns:
            - monthly_return

    Returns
    -------
    cumulative_returns : DataFrame
        columns: ['Strategy', 'Benchmark']
    """

    df = prices_signals.copy()

    strategy_returns = (
        df[df["signal"]]
        .groupby(level="Date")["monthly_future_return"]
        .mean()
    )

    benchmark_returns = sp500_pre["monthly_return"]

    performance = pd.concat(
        [strategy_returns, benchmark_returns],
        axis=1,
        keys=["Strategy", "Benchmark"]
    ).dropna()

    cumulative_returns = (1 + performance).cumprod()

    sharpe = (
        performance["Strategy"].mean()
        / performance["Strategy"].std()
    ) * np.sqrt(12)

    peak = cumulative_returns["Strategy"].cummax()
    max_drawdown = ((cumulative_returns["Strategy"] - peak) / peak).min()

    total_return_strategy = cumulative_returns["Strategy"].iloc[-1] - 1
    total_return_benchmark = cumulative_returns["Benchmark"].iloc[-1] - 1

    results_dir, _ = _results_paths()
    results_path = os.path.join(results_dir, "results.txt")

    with open(results_path, "w") as f:
        f.write("Backtest results\n")
        f.write("----------------\n")
        f.write(f"Sharpe ratio: {sharpe:.2f}\n")
        f.write(f"Max drawdown: {max_drawdown:.2%}\n")
        f.write(f"Total return (Strategy): {total_return_strategy:.2%}\n")
        f.write(f"Total return (Benchmark): {total_return_benchmark:.2%}\n")

    print("Backtest results")
    print("----------------")
    print(f"Sharpe ratio: {sharpe:.2f}")
    print(f"Max drawdown: {max_drawdown:.2%}")
    print(f"Total return (Strategy): {total_return_strategy:.2%}")
    print(f"Total return (Benchmark): {total_return_benchmark:.2%}")
    print(f"✅ Results saved to: {results_path}")

    plot_cumulative_returns(cumulative_returns)

    return cumulative_returns
