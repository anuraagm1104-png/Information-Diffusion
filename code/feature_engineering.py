#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import random
import math
import os
import sys
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas_market_calendars as mcal


# In[2]:


def bipower_variation(log_returns):
    r = log_returns[~np.isnan(log_returns)]
    if len(r) < 2:
        return np.nan
    bv = (np.pi/2)*np.sum(np.abs(r[1:])*np.abs(r[:-1]))
    return bv

def window_features(prices):
    prices_clean = prices.dropna()
    n_obs = len(prices_clean)

    if n_obs < 3:
        return {"RV": np.nan, "BV": np.nan, "jump": np.nan, "signed_return": np.nan, 
                "max_drawdown": np.nan, "n_obs": n_obs}

    log_ret = np.log(prices_clean / prices_clean.shift(1)).dropna().values
    RV = float(np.sum(log_ret**2))
    BV = bipower_variation(log_ret)
    jump = max(RV - BV, 0.0) if not np.isnan(BV) else np.nan
    signed_return = float(np.log(prices_clean.iloc[-1]/prices_clean.iloc[0]))
    running_max = prices_clean.cummax()
    drawdown = (prices_clean - running_max) / running_max
    max_drawdown = float(drawdown.min())

    feats =  {"RV": RV, "BV": BV, "jump": jump, "signed_return": signed_return, 
              "max_drawdown": max_drawdown, "n_obs": n_obs}
    return feats

def closed_window_features(crypto_df, windows):
    results = []
    for ticker, g in crypto_df.groupby("ticker"):
        g = g.sort_values('timestamp').reset_index(drop = True)
        ts_arr = g['timestamp'].values.astype('datetime64[ns]').view("int64")
        close_arr = g['close'].values

        for _, w in windows.iterrows():
            w_start = np.datetime64(w["window_start"].tz_convert("UTC").tz_localize(None), "ns").view("int64")
            w_end = np.datetime64(w["window_end"].tz_convert("UTC").tz_localize(None), "ns").view("int64")
            start_idx = np.searchsorted(ts_arr, w_start, side="left")
            end_idx = np.searchsorted(ts_arr, w_end, side="left")
            if start_idx >= end_idx:
                continue
            prices = pd.Series(close_arr[start_idx:end_idx])
            feats = window_features(prices)
            expected_minutes = int(round(w["window_hours"] * 60))
            feats["coverage_pct"] = 100 * feats["n_obs"] / expected_minutes if expected_minutes > 0 else np.nan

            feats.update({"ticker": ticker, "equity_date": w["equity_date"],
                          "window_type": w["window_type"], "window_hours": w["window_hours"]})
            results.append(feats)

        cols = ["ticker", "equity_date", "window_type", "window_hours", "RV", "BV", "jump", 
                "signed_return", "max_drawdown", "n_obs", "coverage_pct"]

    return pd.DataFrame(results)[cols].sort_values(["ticker", "equity_date"]).reset_index(drop=True)

def low_coverage(window_features, min_coverage_pct = 90):
    df = window_features.copy()
    df['low_coverage_flag'] = df['coverage_pct'] < min_coverage_pct
    return df

def crypto_signals(window_features, btc_ticker = "BTC"):
    rows = []
    for equity_date, g in window_features.groupby("equity_date"):
        g_valid = g.dropna(subset=["RV", "signed_return"])
        if len(g_valid) == 0:
            continue
        btc_row = g_valid[g_valid["ticker"] == btc_ticker]
        altcoin_rows = g_valid[g_valid["ticker"] != btc_ticker]
        rows.append({"equity_date": equity_date,
                     "eq_weighted_RV": g_valid["RV"].mean(),
                     "eq_weighted_return": g_valid["signed_return"].mean(),
                     "eq_weighted_jump": g_valid["jump"].mean(),
                     "cross_sectional_dispersion": g_valid["signed_return"].std(),
                     "btc_RV": btc_row["RV"].iloc[0] if len(btc_row) else np.nan,
                     "btc_return": btc_row["signed_return"].iloc[0] if len(btc_row) else np.nan,
                     "altcoin_eq_weighted_RV": altcoin_rows["RV"].mean() if len(altcoin_rows) else np.nan,
                     "altcoin_eq_weighted_return": altcoin_rows["signed_return"].mean() if len(altcoin_rows) else np.nan,
                     "n_coins_available": len(g_valid)})

    cryp_sig = pd.DataFrame(rows).sort_values("equity_date").reset_index(drop=True)
    return cryp_sig

def freq_conversion(df, timestamp_col="timestamp"):
    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True)
    df["date"] = (df[timestamp_col].dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None))
    daily = (df.sort_values(timestamp_col).groupby(["ticker", "date"], as_index=False).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")))
    return daily


def equity_outcomes(equity_df):
    equity_df = freq_conversion(equity_df)
    df = equity_df.sort_values(["ticker", "date"]).copy()
    df["prior_close"] = df.groupby("ticker")["close"].shift(1)
    df["open_jump"] = np.log(df["open"] / df["prior_close"])
    df["daily_return"] = np.log(df["close"] / df["prior_close"])
    df["parkinson_rv"] = ((1.0 / (4 * np.log(2)))*(np.log(df["high"] / df["low"])) ** 2)
    df["prior_day_rv"] = df.groupby("ticker")["parkinson_rv"].shift(1)
    df["day_of_week"] = pd.to_datetime(df["date"]).dt.dayofweek
    df = df.drop(columns=["prior_close"])
    return df


def master_panel(equity_outcomes, market_signals, windows,
                 crypto_beta_group_map, market_control_tickers):
    equity_outcomes = equity_outcomes.copy()
    all_tickers = set(equity_outcomes["ticker"].unique())
    unmapped = all_tickers - set(crypto_beta_group_map.keys())
    assert not unmapped, (f"These tickers have no crypto_beta_group label: {unmapped}")
    equity_outcomes = equity_outcomes.rename(columns={"date": "equity_date"})
    equity_outcomes["equity_date"] = (pd.to_datetime(equity_outcomes["equity_date"]).dt.normalize())

    market_signals = market_signals.copy()
    market_signals["equity_date"] = (pd.to_datetime(market_signals["equity_date"]).dt.normalize())
    windows_slim = windows[["equity_date", "window_type", "window_hours"]].copy()
    windows_slim["equity_date"] = (pd.to_datetime(windows_slim["equity_date"]).dt.normalize())
    
    assert market_signals["equity_date"].is_unique, ("market_signals contains duplicate dates.")
    assert windows_slim["equity_date"].is_unique, ("windows contains duplicate dates.")
    panel = equity_outcomes.merge(market_signals, on="equity_date", how="left", validate="many_to_one")
    panel = panel.merge(windows_slim, on="equity_date", how="left", validate="many_to_one")
    panel["crypto_beta_group"] = (panel["ticker"].map(crypto_beta_group_map))
    
    if market_control_tickers:
        for ctrl in market_control_tickers:
            ctrl_data = panel.loc[panel["ticker"] == ctrl, ["equity_date", "daily_return", "parkinson_rv"]].copy()
            ctrl_data = ctrl_data.rename(columns={"daily_return": f"{ctrl}_return", "parkinson_rv": f"{ctrl}_rv"})
            assert ctrl_data["equity_date"].is_unique, (f"Control ticker {ctrl} has duplicate dates.")
            panel = panel.merge(ctrl_data, on="equity_date", how="left", validate="many_to_one")
    panel = panel.dropna(subset=["open_jump", "parkinson_rv"]).reset_index(drop=True)
    return panel
