#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
from itertools import combinations
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


# In[2]:


def hac_regression(panel, y_col, x_cols, maxlags = 5):
    data = panel[[y_col] + x_cols].dropna()
    X = sm.add_constant(data[x_cols])
    y = data[y_col]
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    out = pd.DataFrame({"variable": model.params.index, "coef": model.params.values, 
                        "std_err": model.bse.values, "t_stat": model.tvalues.values,
                        "p_value": model.pvalues.values})
    out["n_obs"] = len(data)
    out["r_squared"] = model.rsquared
    return out

def within_date_collinearity(panel, x_cols, date_col, threshold = 0.999, sample_dates = 50):
    if len(x_cols) < 2:
        return []
    dates = panel[date_col].dropna().unique()
    if len(dates) > sample_dates:
        rng = np.random.default_rng(0)
        dates = rng.choice(dates, size=sample_dates, replace=False)

    pair_flags = {pair: 0 for pair in combinations(x_cols, 2)}
    n_checked = 0
    for date in dates:
        sub = panel.loc[panel[date_col] == date, x_cols].dropna()
        if len(sub) < 3:
            continue
        n_checked += 1
        corr = sub.corr().abs()
        for a, b in pair_flags:
            c = corr.loc[a, b]
            if pd.notna(c) and c > threshold:
                pair_flags[(a, b)] += 1

    if n_checked == 0:
        return []
    problems = [(a, b, 100*count / n_checked) for (a, b), count in pair_flags.items()
                if count / n_checked > 0.5]
    return problems

def window_type_interaction_regression(panel, y_col, x_col, window_type_col = "window_type", extended_types = ("weekend", "holiday"), date_col = "equity_date", group_col = "crypto_beta_group", restrict_group = None, maxlags = 5):
    data = panel.copy()
    if restrict_group is not None:
        data = data[data[group_col] == restrict_group]

    data["is_extended"] = data[window_type_col].isin(extended_types).astype(int)
    data["interaction"] = data[x_col] * data["is_extended"]

    cols_needed = [y_col, x_col, "is_extended", "interaction", date_col]
    data = data[cols_needed].dropna()

    X = sm.add_constant(data[[x_col, "is_extended", "interaction"]])
    y = data[y_col]

    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": data[date_col]})

    out = pd.DataFrame({"variable": model.params.index,
                        "coef": model.params.values,
                        "std_err": model.bse.values,
                        "t_stat": model.tvalues.values,
                        "p_value": model.pvalues.values})
    out["n_obs"] = len(data)
    out["n_extended_windows"] = data["is_extended"].sum()
    out["n_regular_windows"] = (data["is_extended"] == 0).sum()
    out["r_squared"] = model.rsquared
    return out


def group_interaction_regression(panel, y_col, x_col, group_col = "crypto_beta_group", reference_group = "placebo", controls = None, maxlags = 5):
    controls = controls or []
    data = panel[panel[group_col].isin(["adjacent", reference_group])].copy()
    data["is_adjacent"] = (data[group_col] == "adjacent").astype(int)
    data["interaction"] = data[x_col] * data["is_adjacent"]

    cols_needed = [y_col, x_col, "is_adjacent", "interaction"] + controls
    data = data[cols_needed].dropna()

    X = sm.add_constant(data[[x_col, "is_adjacent", "interaction"] + controls])
    y = data[y_col]

    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})

    out = pd.DataFrame({"variable": model.params.index, "coef": model.params.values, 
                        "std_err": model.bse.values, "t_stat": model.tvalues.values, 
                        "p_value": model.pvalues.values})
    out["n_obs"] = len(data)
    out["r_squared"] = model.rsquared
    return out

def fama_macbeth(panel, y_col, x_cols, date_col = "equity_date", min_obs_per_date = 5):
    for col in x_cols:
        within_date_var = panel.groupby(date_col)[col].var(ddof=0)
        pct_degenerate = (within_date_var.fillna(0) < 1e-12).mean() * 100
        if pct_degenerate > 50:
            print(f"WARNING: '{col}' has ~zero cross-sectional variation on "
                  f"{pct_degenerate:.0f}% of dates. Fama-MacBeth results for "
                  f"this variable will be meaningless. Use "
                  f"run_pooled_date_clustered_regression() instead for "
                  f"market-wide regressors.")

    collinear_pairs = within_date_collinearity(panel, x_cols, date_col)
    if collinear_pairs:
        for a, b, pct in collinear_pairs:
            print(f"WARNING: '{a}' and '{b}' are near-perfectly collinear "
                  f"WITHIN-DATE on {pct:.0f}% of sampled dates (e.g. one is a "
                  f"market-wide signal times the other as a ticker-level "
                  f"dummy). Per-date regressions cannot separate their "
                  f"effects -- results for both will be numerically arbitrary. "
                  f"Use run_group_interaction_regression() instead for a "
                  f"group x signal interaction test.")

    daily_coefs = []
    for date, g in panel.groupby(date_col):
        data = g[[y_col] + x_cols].dropna()
        if len(data) < min_obs_per_date:
            continue
        X = sm.add_constant(data[x_cols], has_constant="add")
        y = data[y_col]
        try:
            model = sm.OLS(y, X).fit()
            daily_coefs.append(dict(zip(model.params.index, model.params.values)))
        except Exception:
            continue

    coef_df = pd.DataFrame(daily_coefs)
    n_periods = len(coef_df)

    results = []
    for col in coef_df.columns:
        mean_coef = coef_df[col].mean()
        se = coef_df[col].std(ddof=1) / np.sqrt(n_periods)
        t_stat = mean_coef / se if se > 0 else np.nan
        p_value = 2*(1 - sm_norm_cdf(abs(t_stat))) if not np.isnan(t_stat) else np.nan
        results.append({"variable": col, "mean_coef": mean_coef, "fm_std_err": se,
                        "t_stat": t_stat, "p_value": p_value, "n_periods": n_periods})

    return {"summary": pd.DataFrame(results), "daily_coefs": coef_df}

def sm_norm_cdf(x):
    from scipy.stats import norm
    return norm.cdf(x)

def pooled_date_clustered_regression(panel, y_col, x_cols, date_col = "equity_date"):

    data = panel[[y_col, date_col] + x_cols].dropna()
    X = sm.add_constant(data[x_cols])
    y = data[y_col]

    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": data[date_col]})

    out = pd.DataFrame({"variable": model.params.index, "coef": model.params.values, 
                        "std_err": model.bse.values, "t_stat": model.tvalues.values,
                        "p_value": model.pvalues.values})
    out["n_obs"] = len(data)
    out["r_squared"] = model.rsquared
    return out

def multiple_testing_correction(results_list, alpha = 0.05):
    df = pd.DataFrame(results_list)
    reject, adj_pvalues, _, _ = multipletests(df["p_value"], alpha=alpha, method="fdr_bh")
    df["adj_p_value"] = adj_pvalues
    df["significant_after_correction"] = reject
    return df.sort_values("p_value")

def out_of_sample_r2(panel, y_col, x_cols, date_col = "equity_date", min_train_days = 252):
    dates = sorted(panel[date_col].dropna().unique())
    if len(dates) <= min_train_days:
        raise ValueError("Not enough distinct dates for the requested min_train_days.")

    model_sq_errors = []
    naive_sq_errors = []

    for i in range(min_train_days, len(dates)):
        train_dates = dates[:i]
        test_date = dates[i]

        train = panel[panel[date_col].isin(train_dates)][[y_col] + x_cols].dropna()
        test = panel[panel[date_col] == test_date][[y_col] + x_cols].dropna()
        if len(train) < 30 or len(test) == 0:
            continue

        X_train = sm.add_constant(train[x_cols])
        y_train = train[y_col]
        model = sm.OLS(y_train, X_train).fit()

        X_test = sm.add_constant(test[x_cols], has_constant="add")
        y_test = test[y_col]
        y_pred = model.predict(X_test)

        naive_pred = y_train.mean()

        model_sq_errors.extend(((y_test - y_pred) ** 2).tolist())
        naive_sq_errors.extend(((y_test - naive_pred) ** 2).tolist())

    sse_model = np.sum(model_sq_errors)
    sse_naive = np.sum(naive_sq_errors)
    oos_r2 = 1 - sse_model / sse_naive if sse_naive > 0 else np.nan

    return {"oos_r2": oos_r2, "n_predictions": len(model_sq_errors),
            "sse_model": sse_model, "sse_naive": sse_naive}


# In[ ]:




