# Midnight HOD/LOD Projector: ML models

Python models behind the **Midnight HOD/LOD Projector [NY]** TradingView indicator.
For every NQ trading day it forecasts how far the high and low of day will extend beyond
the 00:00 New York open. It updates at every 2-hour checkpoint until 17:00 and produces:

- an **80% zone** for the HOD and the LOD (10th to 90th percentile, conformally calibrated)
- a **50-point target box** on the median forecast inside it
- probabilities that the HOD/LOD is **already in**, and that the **HOD forms before the LOD**

The full design (features, models and the math) is in the spec doc. This repo implements it.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # add your DATABENTO_API_KEY
```

## Workflow

```bash
mhl cost                       # check the Databento cost first
mhl fetch                      # NQ.v.0 1-minute bars, 2010-06-06 -> today, one parquet per year
mhl build                      # sessions, midnight days, features -> data/processed/
mhl evaluate                   # walk-forward validation -> outputs/run_wf_*/summary.md
mhl export                     # Pine parameters -> outputs/pine_export/
mhl evaluate --holdout         # ONLY at the very end: opens 2025+ once
```

No API key yet? `mhl synth` writes synthetic NQ-like bars so the pipeline can be run end to end.
Results on synthetic data say nothing about real accuracy.

## Layout

| Path | What it does |
| --- | --- |
| `src/mhl/data_databento.py` | Databento pulls (GLBX.MDP3, `ohlcv-1m`, `NQ.v.0`), cost check, optional NQ options stats |
| `src/mhl/days.py` | Roll back-adjustment, CME sessions (18:00-17:00), midnight days, 2-hour checkpoint snapshots |
| `src/mhl/features.py` | Volatility, calendar, structure, gamma, and intraday features (no look-ahead) |
| `src/mhl/models/har.py` | HAR range model: the volatility scale |
| `src/mhl/models/quantile.py` | Empirical baseline, linear quantile regression, LightGBM quantile regression |
| `src/mhl/models/conformal.py` | CQR + adaptive conformal inference: the 80% guarantee |
| `src/mhl/models/classifiers.py` | Calibrated logistic models: "already in", "HOD before LOD" |
| `src/mhl/models/regime_hmm.py` | 3-state Gaussian HMM, forward-filtered (no smoothing leakage) |
| `src/mhl/evaluate.py` | Walk-forward folds, metrics, summary report |
| `src/mhl/export_pine.py` | Fits the Pine-computable model and writes constant arrays for the indicator |
| `tests/` | Day-building, leakage, and conformal coverage tests (`pytest`) |

## Optional inputs (`data/external/`)

All optional. Features are skipped when a file is missing. See `data/external/README.md` for formats.

- `vxn.csv`: Cboe VXN daily closes
- `events.csv`: CPI / PPI / NFP / FOMC / GDP / retail sales dates and NY release times
- `earnings.csv`: NDX top-10 earnings dates (`bmo` / `amc`)
- `gamma.csv`: daily call wall, put wall, gamma flip, net GEX

## Validation rules

- Train on years up to Y-2, calibrate the conformal offsets on Y-1, test on Y. Then roll forward.
- 2025+ is the holdout. Run `--holdout` once, at the end, and publish that number.
- Checkpoint features use only bars that started before the checkpoint. HMM regimes use the forward filter only.
- Roll days and half days are excluded from training and scoring.
