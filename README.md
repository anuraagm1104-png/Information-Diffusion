# Information Diffusion from Crypto Markets to US Equities

Crypto trades while US stock markets are closed. This project tests how that information shows up in stock opening gaps, using 1-minute bars for 2021–2025.

## Findings

| Question | Result |
| --- | --- |
| Are opening gaps related to Bitcoin's closed-hours return? | Yes. Slope 0.264 across all stocks, R² 0.149 |
| Is the link stronger in crypto-linked stocks? | Yes. Correlation 0.62 against 0.12 for placebo stocks |
| Is the slope different after weekends and holidays? | No significant difference (p = 0.25) |
| Can it be traded from the open? | No. Sharpe -0.77 with 10 bps costs |

A backtest that also earns the opening gap shows a Sharpe of 4.73. It is not tradeable, because the signal is complete only at the open. The results show shared information, not proof that crypto moves first.

## Method

- **Signal:** crypto log returns, realized variance and jumps between NYSE close and next open.
- **Groups:** crypto-linked (COIN, MSTR, MARA, RIOT, CLSK, NVDA, AMD, PYPL, ARKK), placebo (KO, PG, JNJ, WMT, XLU, XLP, INTC, TXN) and controls (SPY, QQQ, DIA, VIXY).
- **Tests:** pooled and interaction regressions, false discovery rate correction, out-of-sample R², permutation, yearly and proxy checks.

## Run it

Requires Python 3.12+ and an internet connection for split data. Put `equity_data.parquet` and `crypto_data.parquet` (not included) in this folder.

```bash
pip install numpy pandas pyarrow scipy statsmodels matplotlib tqdm yfinance pandas_market_calendars notebook
jupyter notebook main.ipynb
```

## Layout

| File | Purpose |
| --- | --- |
| `main.ipynb` | Runs the study |
| `data_processing.py` | Cleaning, splits, calendar windows, alignment |
| `feature_engineering.py` | Crypto features, daily bars and the panel |
| `analysis.py` | Correlations and plots |
| `hypothesis_testing.py` | Regressions and out-of-sample tests |
| `robustness.py` | Permutation, subperiod, proxy and confound checks |
| `backtest.py` | Strategy and performance diagnostics |
