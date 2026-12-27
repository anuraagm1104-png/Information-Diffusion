#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, norm
from itertools import combinations


# In[2]:


def build_strategy_returns(panel, signal_col = "btc_return", tickers = None, group_col = "crypto_beta_group",
                             restrict_group = "adjacent", position_scale = 1.0, position_cap = 1.0,
                             cost_bps = 10.0, capture_open_jump = False, date_col = "equity_date"):
    data = panel.copy()
    if tickers is not None:
        data = data[data["ticker"].isin(tickers)]
    elif restrict_group is not None:
        data = data[data[group_col] == restrict_group]

    data = data.sort_values(["ticker", date_col]).copy()
    data["intraday_return"] = data["daily_return"] - data["open_jump"]
    data["realized_return"] = data["daily_return"] if capture_open_jump else data["intraday_return"]

    data["position"] = (position_scale * data[signal_col]).clip(-position_cap, position_cap)
    data["turnover"] = data.groupby("ticker")["position"].diff().abs()
    data["turnover"] = data["turnover"].fillna(data["position"].abs())  # first day: full entry cost

    data["cost"] = (cost_bps / 1e4) * data["turnover"]
    data["gross_pnl"] = data["position"] * data["realized_return"]
    data["net_pnl"] = data["gross_pnl"] - data["cost"]

    per_ticker = data[["ticker", date_col, "position", "gross_pnl", "cost", "net_pnl"]]

    portfolio = data.groupby(date_col).agg(n_tickers_held=("ticker", "count"),
                                           gross_pnl=("gross_pnl", "mean"),
                                           cost=("cost", "mean"),
                                           net_pnl=("net_pnl", "mean")).reset_index()

    return {"per_ticker": per_ticker, "portfolio": portfolio}

def performance_metrics(returns, periods_per_year = 252):
    returns = returns.dropna()
    n = len(returns)
    ann_return = returns.mean() * periods_per_year
    ann_vol = returns.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan

    downside = returns[returns < 0]
    downside_vol = downside.std(ddof=1) * np.sqrt(periods_per_year) if len(downside) > 1 else np.nan
    sortino = ann_return / downside_vol if downside_vol and downside_vol > 0 else np.nan

    cum_returns = (1 + returns).cumprod()
    running_max = cum_returns.cummax()
    drawdown = (cum_returns - running_max) / running_max
    max_drawdown = drawdown.min()
    calmar = ann_return / abs(max_drawdown) if max_drawdown < 0 else np.nan

    return {"n_obs": n, "ann_return": ann_return, "ann_vol": ann_vol,
            "sharpe": sharpe, "sortino": sortino, "max_drawdown": max_drawdown,
            "calmar": calmar, "skew": skew(returns), "kurtosis": kurtosis(returns, fisher=False),
            "win_rate": (returns > 0).mean()}


def deflated_sharpe_ratio(returns, n_trials, sr_benchmark = 0.0, periods_per_year = 252):
    returns = returns.dropna()
    n_obs = len(returns)
    daily_sr = returns.mean() / returns.std(ddof=1)
    sr = daily_sr * np.sqrt(periods_per_year)  # annualized

    g = skew(returns)
    k = kurtosis(returns, fisher=False)  # non-excess kurtosis (normal = 3)

    # standard error of the Sharpe ratio estimator, adjusted for skew/kurtosis
    # (Mertens 2002 / Bailey-Lopez de Prado formulation), in DAILY units
    sr_se_daily = np.sqrt((1 - g * daily_sr + ((k - 1) / 4) * daily_sr**2) / (n_obs - 1))
    sr_se = sr_se_daily * np.sqrt(periods_per_year)

    euler_mascheroni = 0.5772156649
    if n_trials > 1:
        expected_max_sr = sr_se * ((1 - euler_mascheroni) * norm.ppf(1 - 1 / n_trials) + euler_mascheroni * norm.ppf(1 - 1 / (n_trials * np.e)))
    else:
        expected_max_sr = 0.0

    z = (sr - sr_benchmark - expected_max_sr) / sr_se if sr_se > 0 else np.nan
    dsr = norm.cdf(z)  # probability the true Sharpe exceeds the benchmark, deflated for n_trials

    return {"observed_sharpe": sr, "n_trials": n_trials, "expected_max_sharpe_by_chance": expected_max_sr,
            "sharpe_std_error": sr_se, "z_score": z, "deflated_sharpe_ratio": dsr,
            "interpretation": "DSR is the probability your true Sharpe is positive, "
                              "AFTER accounting for how many specifications you tried. "
                               "DSR > 0.95 is a common (not sacred) threshold for 'likely real'."}

def probability_of_backtest_overfitting(returns_matrix, n_splits = 10):
    returns_matrix = returns_matrix.dropna()
    n_obs, n_strategies = returns_matrix.shape
    block_size = n_obs // n_splits
    if block_size < 5:
        raise ValueError(f"n_splits={n_splits} too high for n_obs={n_obs}; reduce n_splits.")

    blocks = [returns_matrix.iloc[i * block_size:(i + 1) * block_size] for i in range(n_splits)]

    half = n_splits // 2
    logits = []

    for train_idx in combinations(range(n_splits), half):
        test_idx = [i for i in range(n_splits) if i not in train_idx]

        train_data = pd.concat([blocks[i] for i in train_idx])
        test_data = pd.concat([blocks[i] for i in test_idx])

        train_sharpe = train_data.mean() / train_data.std(ddof=1)
        test_sharpe = test_data.mean() / test_data.std(ddof=1)

        best_in_sample = train_sharpe.idxmax()
        # relative rank of that same strategy, out-of-sample (1 = best, 0 = worst)
        oos_rank = test_sharpe.rank(pct=True)[best_in_sample]

        # logit: >0 means the in-sample winner beat the OOS median; <=0 means it didn't
        oos_rank_clipped = np.clip(oos_rank, 1e-6, 1 - 1e-6)  # avoid log(0)/log(inf)
        logit = np.log(oos_rank_clipped / (1 - oos_rank_clipped))
        logits.append(logit)

    logits = np.array(logits)
    pbo = np.mean(logits <= 0)

    return {"pbo": pbo, "n_combinations_tested": len(logits),"logit_distribution": logits,
            "interpretation": "Fraction of train/test splits where the in-sample-best "
                              "strategy underperformed the out-of-sample median. "
                              "Lower is better; below ~0.2-0.3 is generally reassuring."}

def pnl_concentration_check(returns, top_n = 10):
    returns = returns.dropna().sort_values(ascending=False)
    total_pnl = returns.sum()

    top_days = returns.head(top_n)
    cum_contribution = top_days.cumsum() / total_pnl if total_pnl != 0 else np.nan

    out = pd.DataFrame({"date": top_days.index, "daily_pnl": top_days.values,
                        "pct_of_total_pnl": 100 * top_days.values / total_pnl if total_pnl != 0 else np.nan,
                        "cumulative_pct_of_total": 100 * cum_contribution.values})
    return out


def performance_excluding_top_days(returns, n_exclude = 5, periods_per_year = 252):
    returns = returns.dropna()
    top_dates = returns.sort_values(ascending=False).head(n_exclude).index
    trimmed = returns.drop(top_dates)
    return performance_metrics(trimmed, periods_per_year)


# In[ ]:




