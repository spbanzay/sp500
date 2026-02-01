import os
import sys
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from scripts.memory_reducer import memory_reducer
from scripts.preprocessing import preprocess_prices, preprocess_sp500
from scripts.create_signal import create_signal
from scripts.backtester import run_backtest


def main():
    print("=== Backtesting SP500 Stock Picking Strategy ===")

    data_dir = os.path.join(PROJECT_ROOT, "data")

    prices_path = os.path.join(data_dir, "stock_prices.csv")
    sp500_path = os.path.join(data_dir, "sp500.csv")

    print("Loading and optimizing data...")
    prices_raw = memory_reducer(prices_path)
    sp500_raw = memory_reducer(sp500_path)

    print("Preprocessing prices...")
    prices_pre = preprocess_prices(prices_raw)

    print("Preprocessing SP500...")
    sp500_pre = preprocess_sp500(sp500_raw)

    print("Creating momentum signal...")
    prices_signals = create_signal(prices_pre)

    print("Running backtest...")
    run_backtest(prices_signals, sp500_pre)

    print("=== DONE ===")


if __name__ == "__main__":
    main()
