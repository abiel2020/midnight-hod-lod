# External inputs (optional)

Drop these CSVs here. Each is optional; the matching features are skipped if a file is missing.
Dates are NY calendar dates (YYYY-MM-DD).

## vxn.csv
Cboe Nasdaq-100 volatility index daily close (free from Cboe or FRED series VXNCLS).
```
date,close
2024-01-02,18.41
```

## events.csv
Scheduled macro releases. `time` is NY time, 24h. Event names:
CPI, PPI, NFP, FOMC, FOMC_MINUTES, GDP, RETAIL.
```
date,time,event
2024-01-11,08:30,CPI
2024-01-31,14:00,FOMC
```

## earnings.csv
Earnings for the NDX top-10 names. `timing` = `bmo` (before market open) or `amc` (after close).
An `amc` report counts toward the next trading day.
```
date,ticker,timing
2024-01-30,MSFT,amc
```

## gamma.csv
Gamma levels known BEFORE the date (e.g. computed from the prior day's open interest), in NQ points.
```
date,call_wall,put_wall,flip,net_gex
2024-01-02,17200,16600,16850,1.2e9
```
