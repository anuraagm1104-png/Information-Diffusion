#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import statsmodels.api as sm
from hypothesis_testing import pooled_date_clustered_regression


# In[2]:


def permutation_test(panel, y_col, x_col, date_col = "equity_date", n_permutations = 500, seed = 42, debug = False):
    rng = np.random.default_rng(seed)

    # actual result
    actual = pooled_date_clustered_regression(panel, y_col, [x_col], date_col)
    actual_coef = actual.loc[actual["variable"] == x_col, "coef"].iloc[0]

    # map each unique date to its (constant, market-wide) signal value
    date_signal_map = panel.groupby(date_col)[x_col].first()
    unique_dates = date_signal_map.index.values
    signal_values = date_signal_map.values

    null_coefs = []
    last_error = None
    n_failed = 0

    for i in range(n_permutations):
        shuffled_values = rng.permutation(signal_values)
        shuffled_map = pd.Series(shuffled_values, index=unique_dates)

        panel_shuffled = panel.copy()
        panel_shuffled[x_col] = panel_shuffled[date_col].map(shuffled_map)

        if debug and i == 0:
            # first iteration: let it raise for real, no try/except, so you
            # see the actual traceback instead of a swallowed exception
            result = pooled_date_clustered_regression(panel_shuffled, y_col, [x_col], date_col)
            null_coefs.append(result.loc[result["variable"] == x_col, "coef"].iloc[0])
            continue

        try:
            result = pooled_date_clustered_regression(panel_shuffled, y_col, [x_col], date_col)
            null_coefs.append(result.loc[result["variable"] == x_col, "coef"].iloc[0])
        except Exception as e:
            n_failed += 1
            last_error = e
            continue

    if len(null_coefs) == 0:
        raise RuntimeError(f"All {n_permutations} permutations failed. Last error was: "
                           f"{type(last_error).__name__}: {last_error}. "
                           f"Re-run with debug=True to see the full traceback on the first attempt.")
    if n_failed > 0:
        print(f"WARNING: {n_failed}/{n_permutations} permutation attempts failed "
              f"and were skipped. Last error: {type(last_error).__name__}: {last_error}")

    null_coefs = np.array(null_coefs)
    empirical_p = (np.sum(np.abs(null_coefs) >= np.abs(actual_coef)) + 1) / (len(null_coefs) + 1)

    return {"actual_coef": actual_coef, "null_mean": null_coefs.mean(), "null_std": null_coefs.std(),
            "n_permutations_run": len(null_coefs), "n_permutations_failed": n_failed,
            "empirical_p_value": empirical_p, "null_distribution": null_coefs}

def subsample_stability(panel, y_col, x_col, date_col = "equity_date", regimes = None):
    if regimes is None:
        regimes = {"2021_bull": ("2021-01-01", "2021-12-31"),
                   "2022_winter": ("2022-01-01", "2022-12-31"),
                   "2023_recovery": ("2023-01-01", "2023-12-31"),
                   "2024_etf_halving": ("2024-01-01", "2024-12-31"),
                   "2025": ("2025-01-01", "2025-12-31")}
    rows = []
    panel = panel.copy()
    panel[date_col] = pd.to_datetime(panel[date_col])

    for regime_name, (start, end) in regimes.items():
        subset = panel[(panel[date_col] >= start) & (panel[date_col] <= end)]
        if len(subset) < 30:
            rows.append({"regime": regime_name, "n_obs": len(subset),
                         "coef": np.nan, "p_value": np.nan, "note": "insufficient data"})
            continue
        try:
            result = pooled_date_clustered_regression(subset, y_col, [x_col], date_col)
            r = result[result["variable"] == x_col].iloc[0]
            rows.append({"regime": regime_name, "n_obs": len(subset),
                         "coef": r["coef"], "std_err": r["std_err"],
                         "p_value": r["p_value"], "note": ""})
        except Exception as e:
            rows.append({"regime": regime_name, "n_obs": len(subset),
                         "coef": np.nan, "p_value": np.nan, "note": str(e)})

    return pd.DataFrame(rows)

def crypto_proxy_robustness(panel, y_col, candidate_x_cols, date_col = "equity_date"):
    rows = []
    for x_col in candidate_x_cols:
        try:
            result = pooled_date_clustered_regression(panel, y_col, [x_col], date_col)
            r = result[result["variable"] == x_col].iloc[0]
            rows.append({"crypto_proxy": x_col, "coef": r["coef"], "std_err": r["std_err"],
                         "t_stat": r["t_stat"], "p_value": r["p_value"], "r_squared": r["r_squared"]})
        except Exception as e:
            rows.append({"crypto_proxy": x_col, "coef": np.nan, "p_value": np.nan, "note": str(e)})

    return pd.DataFrame(rows)

def confound_control_check(panel, y_col, x_col, confound_cols, date_col = "equity_date"):
    without = pooled_date_clustered_regression(panel, y_col, [x_col], date_col)
    with_confounds = pooled_date_clustered_regression(panel, y_col, [x_col] + confound_cols, date_col)

    r_without = without[without["variable"] == x_col].iloc[0]
    r_with = with_confounds[with_confounds["variable"] == x_col].iloc[0]

    pct_change = 100 * (r_with["coef"] - r_without["coef"]) / r_without["coef"] if r_without["coef"] != 0 else np.nan

    return pd.DataFrame([{"specification": "without_confounds", "coef": r_without["coef"],
                          "p_value": r_without["p_value"], "r_squared": r_without["r_squared"]},
                         {"specification": "with_confounds", "coef": r_with["coef"],
                          "p_value": r_with["p_value"], "r_squared": r_with["r_squared"]},
                         {"specification": "pct_coef_change", "coef": pct_change, "p_value": np.nan, "r_squared": np.nan}])


# In[ ]:




