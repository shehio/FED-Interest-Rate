# FED-Interest-Rate

Prediction of the FED interest rate (effective federal funds rate) from macroeconomic features such as unemployment and inflation.

## Approach

The analysis lives in a single notebook, [`code/model_interest_rate.ipynb`](code/model_interest_rate.ipynb), and walks through:

1. **OLS regression** (statsmodels) of the fed funds rate on all features, with influence plots (Cook's distance) to spot outliers.
2. **Feature selection** — refitting the OLS model with each feature removed in turn, comparing p-values, plus a correlation-matrix heat map. Many features are strongly correlated; unemployment rate and inflation rate stand out (see [`papers/Plan.txt`](papers/Plan.txt)).
3. **Tree ensembles** — random forest and gradient boosting regressors (scikit-learn) to compare feature importances against the OLS findings.
4. **Logistic regression** on `RateChangeInd` to classify whether the rate moves up or down.
5. **Time-series modeling** — Augmented Dickey-Fuller test for stationarity, autocorrelation plot, and a univariate ARIMA(5, 1, 0) fit with residual diagnostics.
6. **Correcting the regression** — refitting with an intercept, testing every series for stationarity, refitting on first differences, and scoring the result on the held-out test split. The headline R-squared of 0.942 turns out to be a spurious regression on trending index levels; once the series are stationary nothing generalises out of sample.

## Data

Quarterly data is checked into [`data/`](data/) as CSVs (training and test splits), with the following columns:

| Column | Description |
| --- | --- |
| `GDPDeflat` | GDP deflator |
| `CPIRate` | Consumer Price Index |
| `UnemployRate` | Unemployment rate (%) |
| `InflationRate` | Inflation rate (%) |
| `PCED` | Personal Consumption Expenditures deflator |
| `FedFundsRate` | Effective federal funds rate (%) — regression target |
| `RateChange` | Quarter-over-quarter change in the rate |
| `RateChangeInd` | 1 if the rate went up, 0 otherwise — classification target |

## Setup

Requires Python 3. From the repo root:

```sh
pip install -r requirements.txt
jupyter notebook code/model_interest_rate.ipynb
```

The notebook reads the CSVs via relative paths (`../data/...`), so it expects to run from the `code/` directory — Jupyter does this automatically when you open the notebook as above.

Note: the ARIMA cell uses `statsmodels.tsa.arima_model.ARIMA`, which was removed in statsmodels 0.13 — hence the version pin in `requirements.txt`.
