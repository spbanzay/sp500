# 📈 Stock Picking Backtest on S&P 500

## Overview

This project implements a **stock picking backtest strategy** on historical S&P 500 constituents data.  
The goal is to build a simple quantitative strategy based on **momentum (past performance)** and compare its performance against the **S&P 500 index as a benchmark**.

The project focuses on:
- working with **messy financial data**
- handling **missing values and outliers**
- optimizing **memory usage**
- building a **vectorized backtesting framework**
- avoiding **look-ahead bias**
- communicating results via plots and summary metrics

⚠️ **Important note**:  
The dataset quality is intentionally poor. The objective is **not** to perfectly clean the data, but to identify and mitigate major issues commonly encountered in real financial datasets.


## Strategy Description

The strategy is a **monthly momentum stock picking strategy**:

- At the end of each month:
  - compute a signal for each stock based on its **average monthly return over the past 12 months**
  - select the **top 20 stocks**
  - invest **$1 in each selected stock** (total $20)
- Hold positions for one month
- Rebalance monthly

The benchmark strategy consists of investing **$20 in the S&P 500 index**.


## Learning Objectives

By completing this project, you will learn how to:

- Optimize data types to reduce memory usage
- Perform exploratory data analysis (EDA) on financial time series
- Detect and handle missing values and outliers
- Resample time series data and compute returns
- Build a simple quantitative signal
- Implement a vectorized backtesting framework
- Compare a custom strategy to a benchmark
- Visualize cumulative returns
- Structure a data science project in a clean, modular way


## Project Structure

```text
project/
│   README.md
│   requirements.txt
│
├── data/
│   ├── sp500.csv
│   └── stock_prices.csv
│
├── notebook/
│   └── analysis.ipynb
│
├── scripts/
│   ├── memory_reducer.py
│   ├── preprocessing.py
│   ├── create_signal.py
│   ├── backtester.py
│   └── main.py
│
└── results/
    ├── plots/
    ├── results.txt
    └── outliers.txt
```

## Authors
- Sardana Banzaraktsaeva: @sbanzara
- Talgat Appassov @tappasso