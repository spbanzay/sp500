# prices_pre:
# - index: (Date, Ticker)
# - columns: Price, monthly_past_return, monthly_future_return
# - frequency: monthly (month-end)

# sp500_pre:
# - index: Date
# - columns: adj_close, monthly_return
# - frequency: monthly (month-end)

import pandas as pd
import numpy as np


PRICE_MIN = 0.1
PRICE_MAX = 10_000.0

RETURN_UPPER = 1.0    # > 1  => outlier
RETURN_LOWER = -0.5   # < -0.5 => outlier

CRISIS_START = "2008-01-01"
CRISIS_END = "2009-12-31"


def _ensure_datetime(df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    if date_col not in df.columns:
        raise KeyError(f"Expected '{date_col}' column.")
    if not np.issubdtype(df[date_col].dtype, np.datetime64):
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    return df


def _returns_outlier_mask(dates: pd.Series) -> pd.Series:
    """True where we ARE allowed to correct (i.e., not in 2008-2009 crisis period)."""
    dates = pd.to_datetime(dates)
    in_crisis = (dates >= CRISIS_START) & (dates <= CRISIS_END)
    return ~in_crisis


def _replace_return_outliers_with_last_valid(
    df: pd.DataFrame, return_col: str
) -> pd.Series:
    """
    Replace outliers in return_col by last available (previous) valid value within each ticker.
    Outliers defined as > RETURN_UPPER or < RETURN_LOWER, excluding 2008-2009.
    """

    allowed_to_fix = _returns_outlier_mask(df["Date"])

    is_outlier = allowed_to_fix & (
        (df[return_col] > RETURN_UPPER) | (df[return_col] < RETURN_LOWER)
    )

    fixed = (
        df[return_col]
        .mask(is_outlier)
        .groupby(df["Ticker"], sort=False)
        .ffill()
    )
    return fixed


def preprocess_prices(prices_wide: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess stock prices dataset (wide format: Date + ticker columns).

    Steps (per spec):
    1) Resample to month-end, keep last value
    2) Remove price outliers outside [$0.1, $10,000]
    3) Compute monthly_past_return and monthly_future_return
    4) Replace return outliers (>1 or <-0.5) with last valid value per ticker,
       excluding 2008-2009 period from correction
    5) Fill missing values using last available value per ticker (ffill)
    6) Drop remaining missing values
    7) Print prices.isna().sum() (as required)

    Returns
    -------
    pd.DataFrame with MultiIndex (Date, Ticker) and columns:
        Price, monthly_past_return, monthly_future_return
    """
    df = _ensure_datetime(prices_wide, "Date").copy()

    tickers = [c for c in df.columns if c != "Date"]
    long = df.melt(id_vars="Date", value_vars=tickers, var_name="Ticker", value_name="Price")

    long = long.dropna(subset=["Price"])

    long = long.sort_values(["Ticker", "Date"], kind="mergesort")

    long_idx = long.set_index("Date")
    monthly_price = (
        long_idx.groupby("Ticker")["Price"]
        .resample("ME")
        .last()
        .dropna()
        .reset_index()
    )

    monthly_price = monthly_price[
        (monthly_price["Price"] >= PRICE_MIN) & (monthly_price["Price"] <= PRICE_MAX)
    ].copy()

    monthly_price = monthly_price.sort_values(["Ticker", "Date"], kind="mergesort")

    monthly_price["monthly_past_return"] = (
        monthly_price.groupby("Ticker")["Price"].pct_change()
    )

    monthly_price["monthly_future_return"] = (
        monthly_price.groupby("Ticker")["Price"].shift(-1) / monthly_price["Price"] - 1.0
    )

    monthly_price["monthly_past_return"] = _replace_return_outliers_with_last_valid(
        monthly_price, "monthly_past_return"
    )
    monthly_price["monthly_future_return"] = _replace_return_outliers_with_last_valid(
        monthly_price, "monthly_future_return"
    )

    monthly_price[["Price", "monthly_past_return", "monthly_future_return"]] = (
        monthly_price
        .groupby("Ticker")[["Price", "monthly_past_return", "monthly_future_return"]]
        .ffill()
    )

    monthly_price = monthly_price.dropna(subset=["Price", "monthly_past_return", "monthly_future_return"])

    out = monthly_price.set_index(["Date", "Ticker"]).sort_index()

    print(out.isna().sum())

    return out


def preprocess_sp500(sp500: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess S&P 500 benchmark data.

    Steps:
    1) Convert Date to datetime and sort ascending
    2) Resample to month-end, keep last value
    3) Compute historical monthly returns on Adjusted Close

    Returns
    -------
    pd.DataFrame indexed by Date (month-end) with columns:
        adj_close, monthly_return
    """
    df = _ensure_datetime(sp500, "Date").copy()
    df = df.sort_values("Date")

    if "Adjusted Close" not in df.columns:
        raise KeyError("Expected 'Adjusted Close' column in sp500 data.")

    monthly = (
        df.set_index("Date")["Adjusted Close"]
        .resample("ME")
        .last()
        .to_frame(name="adj_close")
    )

    monthly["monthly_return"] = monthly["adj_close"].pct_change()

    monthly = monthly.dropna(subset=["monthly_return"])

    return monthly
