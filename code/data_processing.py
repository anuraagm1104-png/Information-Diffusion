#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import yfinance as yf
import pandas_market_calendars as mcal


# In[ ]:


def data_describe(data):
    print("Data Report")
    print("="*40)
    print('Data Shape: ',data.shape)
    for cols in data.columns:
        print (f'Column Name: {cols}; Data Type: {data[cols].dtypes} ')
    print(f'Index Type: {type(data.index)}')
    print("-"*40)
    print(f'Unique Tickers: {len(data['ticker'].unique())}')
    tickdetails = []
    for ticker, tickerdf in tqdm(data.groupby('ticker')):
        tickdetails.append({'ticker':ticker, 'data_points': len(tickerdf), 'first_date':tickerdf['timestamp'].min().date(), 'last_date':tickerdf['timestamp'].max().date()})
    tickdesc = pd.DataFrame(tickdetails)
    print('='*40)
    return tickdesc

def data_integrity(data):
    check = []
    for ticker, tickerdf in tqdm(data.groupby('ticker')):
        code1, code2, code3, code4, code5, code6 = 0, 0, 0, 0, 0, 0
        filt = 0
        count_cr1 = ((tickerdf['high'] < tickerdf['low']).sum())/len(tickerdf)
        count_cr2 = ((tickerdf['open'] > tickerdf['high']).sum() or (tickerdf['open'] < tickerdf['low']).sum() or (tickerdf['close'] > tickerdf['high']).sum() and (tickerdf['close'] < tickerdf['low']).sum())/(4*len(tickerdf))
        count_cr3 = ((tickerdf['volume'] <= 0).sum())/len(tickerdf)
        count_cr4 = ((tickerdf['open'] <= 0).sum() + (tickerdf['high'] <= 0).sum() + (tickerdf['low'] <= 0).sum() + (tickerdf['close'] <= 0).sum())/(4*len(tickerdf))
        count_cr5 = ((tickerdf['timestamp'].dt.second > 0).sum() + (tickerdf['timestamp'].dt.microsecond > 0).sum())/(2*len(tickerdf))
        count_cr6 = (len(tickerdf['timestamp']) - len(tickerdf['timestamp'].unique()))/(len(tickerdf['timestamp']))
        check.append({'ticker':ticker, 'high < low':count_cr1, 'oc_range':count_cr2, 'vol < 0':count_cr3, 'price < 0':count_cr4, 'sub_mins':count_cr5, 'duplicates':count_cr6})
    checkdf = pd.DataFrame(check)
    return checkdf

def duplicate_handling(data):
    data = data.drop_duplicates()
    data_list = []
    for ticker, tickerdf in data.groupby('ticker'):
        tickerdf = tickerdf.groupby('timestamp', sort=True, as_index=False).agg(timestamp=('timestamp','first'), open=('open','first'), high=('high','max'), 
                                                                low = ('low','min'), close=('close','last'), volume=('volume','sum'))
        tickerdf['ticker'] = ticker
        data_list.append(tickerdf)

    data = pd.concat(data_list, axis=0)
    data = data.reset_index(drop=True)
    return data

def stock_splits(data):
    start_date = data['timestamp'].min().date()
    end_date = data['timestamp'].max().date()
    stock_actions = yf.download(list(data['ticker'].unique()), start = start_date, end = end_date, actions=True)
    if 'Stock Splits' in stock_actions.columns:
        splits_df = stock_actions['Stock Splits']
        actual_splits = splits_df.loc[(splits_df > 0).any(axis=1), (splits_df > 0).any(axis=0)]
        split_dict = {tick: {idx: val for idx, val in series.items() if val != 0}
                      for tick, series in actual_splits.items()}
    split_adj_list = []
    for ticker, tickerdf in data.groupby('ticker'):
        splits = split_dict.get(ticker, {})
        if not splits:
            split_adj_list.append(tickerdf)
        else:
            split_adjdf = tickerdf.copy()
            for ex_date_str, ratio in splits.items():
                cum_factor = pd.Series(1.0, index = split_adjdf.index)
                ex_date = pd.Timestamp(ex_date_str, tz="UTC")
                before = split_adjdf['timestamp'] < ex_date
                cum_factor.loc[before] /= ratio
                for col in ['open','high','low','close']:
                    split_adjdf[col] = split_adjdf[col]*cum_factor
                split_adjdf['volume'] = split_adjdf['volume']/cum_factor
            split_adj_list.append(split_adjdf)
    split_adj_df = pd.concat(split_adj_list, axis=0)
    split_adj_df = split_adj_df.reset_index(drop=True)
    return split_adj_df

def closed_windows(start_date = "2021-01-01", end_date = "2025-12-31", calender = "NYSE"):
    cal = mcal.get_calendar(calender)
    schedule = cal.schedule(start_date, end_date)
    schedule = schedule.rename(columns={"market_open": "window_end", "market_close": "day_close"})
    schedule["window_start"] = schedule["day_close"].shift(1)
    schedule["window_hours"] = (schedule["window_end"] - schedule["window_start"]).dt.total_seconds() / 3600

    schedule = schedule.dropna(subset=['window_start']).reset_index().rename(columns = {'index':"equity_date"})
    schedule['equity_date'] = pd.to_datetime(schedule['equity_date']).dt.date
    schedule['window_type'] = 'regular'

    schedule.loc[schedule["window_hours"] > 20, "window_type"] = "holiday"
    schedule.loc[schedule["window_hours"] > 55, "window_type"] = "weekend" 
    schedule.loc[schedule["window_hours"] > 70, "window_type"] = "holiday"

    return schedule[["equity_date", "window_start", "window_end", "window_hours", "window_type"]]

def calendar_check(windows, spot_check_dates):
    windows = windows.copy()
    windows['equity_date'] = pd.to_datetime(windows['equity_date']).dt.normalize()
    targets = pd.to_datetime(spot_check_dates).normalize()
    available_dates = windows['equity_date'].unique()
    out = windows[windows['equity_date'].isin(targets)]
    missing = set(targets) - set(available_dates)
    if missing:
        print(f"WARNING: {missing} not found in data (likely not a trading day or missing data).")
    return out

def leak_check(crypto_df, windows):
    violations = []
    crypto_df = crypto_df.sort_values('timestamp')

    for ticker, g in tqdm(crypto_df.groupby('ticker')):
        ts = g['timestamp']
        for _, w in windows.iterrows():
            mask = (ts >= w['window_start']) & (ts < w['window_end'])
            sliced = ts[mask]
            if len(sliced) > 0 and sliced.max() >= w["window_end"]:
                violations.append((ticker, w["equity_date"], sliced.max(), w["window_end"]))

    report = {"n_windows_checked": len(windows)*crypto_df["ticker"].nunique(),
              "n_violations": len(violations),
              "status": "PASS" if len(violations) == 0 else "FAIL -- lookahead leakage detected"}
    return report, pd.DataFrame(violations, columns=["ticker", "equity_date", "max_ts_used", "window_end"])

def crypto_missing_summary(crypto_df, windows, missing_threshold = 5):
    results = []
    for ticker, g in tqdm(crypto_df.groupby('ticker')):
        g = g.sort_values('timestamp')
        ts = g['timestamp']
        window = windows[windows['equity_date']> ts.iloc[0].date()]
        for _, w in windows.iterrows():
            mask = (ts >= w["window_start"]) & (ts < w["window_end"])
            actual = mask.sum()
            expected = int(round(w["window_hours"] * 60))
            missing_pct = 100 * (1 - actual / expected) if expected > 0 else np.nan
            results.append({"ticker": ticker, "equity_date": w["equity_date"], "window_type": w["window_type"],
                            "expected_minutes": expected, "actual_minutes": actual, "missing_pct": missing_pct})
    df = pd.DataFrame(results)
    df["flagged"] = df["missing_pct"] > missing_threshold

    summary = df.groupby("ticker").agg(n_windows=("equity_date", "count"), n_flagged=("flagged", "sum"),
                                               pct_windows_flagged=("flagged", "mean"), avg_missing_pct=("missing_pct", "mean"),
                                               worst_missing_pct=("missing_pct", "max")).reset_index()
    summary["pct_windows_flagged"] *= 100
    summary = summary.sort_values("pct_windows_flagged", ascending=False)
    return df, summary

def equity_missing_summary(equity_data, missing_threshold=5, value_col="close", inclusive="both"):
    ts = pd.to_datetime(equity_data["timestamp"], utc=True)
    ny = ts.dt.tz_convert("America/New_York")
    ts_naive = ts.dt.tz_localize(None).astype("datetime64[ns]")
    schedule = mcal.get_calendar("NYSE").schedule(ny.min().date(), ny.max().date())
    stamps, days = [], []
    for day, o, c in zip(schedule.index, schedule["market_open"], schedule["market_close"]):
        g = pd.date_range(o, c, freq="1min", inclusive=inclusive)
        stamps.append(g.tz_convert("UTC").tz_localize(None).values.astype("datetime64[ns]"))
        days.append(np.full(len(g), day.date()))
    grid = pd.DataFrame({"timestamp": np.concatenate(stamps),
                         "trading_day": np.concatenate(days)})
    expected = grid.groupby("trading_day").size().rename("expected_minutes")
    d = pd.DataFrame({"ticker": equity_data["ticker"].values,
                      "timestamp": ts_naive.values})
    d = d[equity_data[value_col].notna().values].drop_duplicates()
    d = d.merge(grid, on="timestamp", how="inner")   # inner join drops pre/post-market bars
    actual = d.groupby(["ticker", "trading_day"]).size()
    idx = pd.MultiIndex.from_product([equity_data["ticker"].unique(), expected.index],
                                     names=["ticker", "trading_day"])
    missingdf = actual.reindex(idx, fill_value=0).rename("actual_minutes").reset_index()
    missingdf["expected_minutes"] = missingdf["trading_day"].map(expected)
    missingdf["missing_pct"] = 100 * (1 - missingdf["actual_minutes"] / missingdf["expected_minutes"])
    missingdf["flagged"] = missingdf["missing_pct"] > missing_threshold

    summary = (missingdf.groupby("ticker")
               .agg(n_windows=("trading_day", "count"),
                    n_flagged=("flagged", "sum"),
                    pct_windows_flagged=("flagged", "mean"),
                    avg_missing_pct=("missing_pct", "mean"),
                    worst_missing_pct=("missing_pct", "max"))
               .reset_index())
    summary["pct_windows_flagged"] *= 100
    summary = summary.sort_values("pct_windows_flagged", ascending=False)
    return missingdf, summary

def return_outliers(crypto_df, threshold = 0.15):
    df = crypto_df.sort_values(["ticker", "timestamp"]).copy()
    df["log_ret"] = df.groupby("ticker")["close"].transform(lambda x: np.log(x / x.shift(1)))
    flagged = df[df["log_ret"].abs() > threshold].copy()
    flagged = flagged[["ticker", "timestamp", "close", "log_ret"]].sort_values("log_ret", key=abs, ascending=False)
    summary = flagged.groupby("ticker").agg(n_outliers=("log_ret", "count"),max_abs_return=("log_ret", lambda x: x.abs().max())).reset_index().sort_values("n_outliers", ascending=False)
    return flagged, summary

def crypto_alignment(crypto_df, project_start, project_end, max_ffill_minutes = 5):
    aligned_frames = []
    gap_reports = []

    for ticker, g in tqdm(crypto_df.groupby("ticker")):
        g = g.sort_values("timestamp").set_index("timestamp")
        ticker_start = max(pd.Timestamp(project_start, tz="UTC"), g.index.min())
        ticker_end = min(pd.Timestamp(project_end, tz="UTC") + pd.Timedelta(days=1), g.index.max())

        full_grid = pd.date_range(ticker_start, ticker_end, freq="1min", tz="UTC")
        g_reindexed = g.reindex(full_grid)
        is_missing = g_reindexed["close"].isna()
        gap_id = (is_missing != is_missing.shift()).cumsum()
        gap_lengths = is_missing.groupby(gap_id).transform("sum") * is_missing

        short_gap_mask = is_missing & (gap_lengths <= max_ffill_minutes)
        long_gap_mask = is_missing & (gap_lengths > max_ffill_minutes)

        g_filled = g_reindexed.copy()
        g_filled.loc[short_gap_mask, ["open", "high", "low", "close"]] = np.nan  # placeholder, ffill next
        g_filled[["open", "high", "low", "close"]] = g_filled[["open", "high", "low", "close"]].ffill(limit=max_ffill_minutes)
        g_filled["volume"] = g_filled["volume"].fillna(0)  # no trading happened = 0 volume, not "unknown"
        g_filled["was_filled"] = short_gap_mask
        g_filled["long_gap_flagged"] = long_gap_mask
        g_filled["ticker"] = ticker

        aligned_frames.append(g_filled.reset_index().rename(columns={"index": "timestamp"}))

        gap_reports.append({"ticker": ticker, "usable_start": ticker_start, "usable_end": ticker_end,
                            "n_short_gaps_filled": short_gap_mask.sum(), "n_long_gap_minutes_flagged": long_gap_mask.sum(),
                            "pct_still_missing": 100*g_filled["close"].isna().mean()})

    crypto_grid = pd.concat(aligned_frames, ignore_index=True)
    gap_report = pd.DataFrame(gap_reports)
    return crypto_grid, gap_report

def equity_alignment(data, start_date, end_date, max_ffill_minutes = 5):
    data['timestamp'] = data['timestamp'].dt.tz_convert("America/New_York")
    t = data['timestamp'].dt.time
    mask = ((t >= pd.Timestamp('09:30').time()) & (t <= pd.Timestamp('16:00').time()) & (data['timestamp'].dt.dayofweek < 5))
    grid_df = data.loc[mask].copy()
    cal = mcal.get_calendar('NYSE')
    schedule = cal.schedule(start_date, end_date)
    day_grids = [pd.date_range(start=o, end=c, freq='1min') for o, c in zip(schedule['market_open'], schedule['market_close'])]
    flat_day_grids = pd.Index(pd.concat([pd.Series(grid) for grid in day_grids], ignore_index = True))
    clean_grid = []
    report = []
    for ticker, tickerdf in data.groupby('ticker'):
        g = pd.DataFrame({'timestamp':flat_day_grids})
        tickerdf = pd.merge(g, tickerdf, on='timestamp', how='left')
        tickerdf['ticker'] = ticker
        tickerdf = tickerdf.sort_values('timestamp').copy()
        is_na = tickerdf['close'].isna()
        run_id = (~is_na).cumsum()
        run_len = is_na.groupby(run_id).transform('sum')
        short_gap = is_na & (run_len <= max_ffill_minutes)
        long_gap = is_na & (run_len > max_ffill_minutes)
        ffilled = tickerdf[['open', 'high', 'low', 'close']].ffill()
        tickerdf.loc[short_gap, ['open', 'high', 'low', 'close']] = ffilled.loc[short_gap]
        tickerdf.loc[short_gap, 'volume'] = 0.0
        tickerdf['is_synthetic'] = short_gap
        n_before = len(tickerdf)
        tickerdf = tickerdf.loc[~long_gap].reset_index(drop=True)

        report.append({'ticker': ticker, 'n_bars': n_before, 'n_short_gap_ffilled': int(short_gap.sum()),
                       'n_long_gap_dropped': int(long_gap.sum()), 'n_remaining': len(tickerdf)})

        clean_grid.append(tickerdf)
    equity_grid = pd.concat(clean_grid, axis=0)
    gap_report = pd.DataFrame(report)
    return equity_grid, gap_report

def coverage_summary(df, start_date, end_date, expected_freq_per_day = 391):
    target_days = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days + 1
    if expected_freq_per_day == 391:
        target_days = int(target_days*(252/365))
    expected_total = target_days*expected_freq_per_day
    rows = []
    for ticker, g in df.groupby("ticker"):
        dates = pd.to_datetime(g["timestamp"])
        in_window = dates[(dates >= start_date) & (dates <= end_date)]
        rows.append({"ticker": ticker, "first_available": dates.min(), "last_available": dates.max(), "n_obs_in_window": len(in_window), 
                     "expected_obs_in_window": expected_total, "pct_coverage": 100 * len(in_window) / expected_total})
    out = pd.DataFrame(rows).sort_values("pct_coverage")
    out["recommend_drop"] = out["pct_coverage"] < 90.0   # tune threshold as discussed
    return out


# In[ ]:




