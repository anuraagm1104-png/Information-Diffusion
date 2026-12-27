#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox


# In[2]:


crypto_signal_cols = ["eq_weighted_RV", "eq_weighted_return", "eq_weighted_jump",
                      "cross_sectional_dispersion", "btc_RV", "btc_return",
                      "altcoin_eq_weighted_RV", "altcoin_eq_weighted_return"]
equity_outcome_cols = ["open_jump", "parkinson_rv", "daily_return"]

def correlation_table(panel, group_col = "crypto_beta_group"):
    rows = []
    def corrs(df, label):
        for sig in crypto_signal_cols:
            for out in equity_outcome_cols:
                if sig in df.columns and out in df.columns:
                    valid = df[[sig, out]].dropna()
                    if len(valid) > 10:
                        r = valid[sig].corr(valid[out])
                        rows.append({"group": label, "signal": sig, "outcome": out,
                                     "correlation": r, "n_obs": len(valid)})

    corrs(panel, "ALL")
    if group_col in panel.columns:
        for grp, g in panel.groupby(group_col):
            corrs(g, grp)
    tab = pd.DataFrame(rows).sort_values(["outcome", "signal", "group"]).reset_index(drop=True)
    return tab

def event_study_by_window_type(panel):
    panel = panel.copy()
    panel["abs_open_jump"] = panel["open_jump"].abs()

    summary = panel.groupby("window_type").agg(n_obs=("open_jump", "count"),
                                               mean_eq_weighted_RV=("eq_weighted_RV", "mean"),
                                               mean_eq_weighted_jump=("eq_weighted_jump", "mean"),
                                               mean_abs_open_jump=("abs_open_jump", "mean"),
                                               mean_parkinson_rv=("parkinson_rv", "mean")).reset_index()

    return summary.sort_values("mean_eq_weighted_RV")

def autocorrelation_diagnostic(panel, col = "parkinson_rv", nlags = 10):
    rows = []
    for ticker, g in panel.groupby("ticker"):
        series = g.sort_values("equity_date")[col].dropna()
        if len(series) < nlags + 5:
            continue
        lb_test = acorr_ljungbox(series, lags=[nlags], return_df=True)
        acf_vals = acf(series, nlags=nlags, fft=True)
        rows.append({"ticker": ticker,
                     "ljungbox_stat": lb_test["lb_stat"].iloc[0],
                     "ljungbox_pvalue": lb_test["lb_pvalue"].iloc[0],
                     "acf_lag1": acf_vals[1],
                     "significant_autocorrelation": lb_test["lb_pvalue"].iloc[0] < 0.05})
    return pd.DataFrame(rows).sort_values("ljungbox_pvalue")

def scatter_plot_by_group(panel, x_col, y_col, group_col = "crypto_beta_group"):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"adjacent": "tab:red", "placebo": "tab:blue", "control": "tab:gray"}

    for grp, g in panel.groupby(group_col):
        valid = g[[x_col, y_col]].dropna()
        ax.scatter(valid[x_col], valid[y_col], alpha=0.4, s=12,
                   label=grp, color=colors.get(grp, "black"))
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f"{y_col} vs {x_col}, by group")
    ax.legend()
    fig.tight_layout()
    plt.show()


# In[ ]:




