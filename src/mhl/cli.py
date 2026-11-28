"""Command line entry point:  mhl <command> [options]

  cost       estimate Databento cost for the NQ 1-minute pull
  fetch      download NQ (and optionally ES) 1-minute bars into data/raw/
  synth      write synthetic test bars instead (no API key needed)
  build      build days, sessions, features (cached in data/processed/)
  evaluate   walk-forward validation  (--holdout to open the final test once)
  export     write Pine parameters for the TradingView indicator
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import Config


def _cfg(a) -> Config:
    cfg = Config()
    if getattr(a, "start", None):
        cfg.start = a.start
    if getattr(a, "end", None):
        cfg.end = a.end
    if getattr(a, "data_dir", None):
        cfg.data_dir = Path(a.data_dir)
    if getattr(a, "out_dir", None):
        cfg.out_dir = Path(a.out_dir)
    if getattr(a, "first_test_year", None):
        cfg.first_test_year = a.first_test_year
    if getattr(a, "holdout_year", None):
        cfg.holdout_year = a.holdout_year
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(prog="mhl", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir")
    p.add_argument("--out-dir")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("cost", "fetch"):
        s = sub.add_parser(name)
        s.add_argument("--start")
        s.add_argument("--end")
        s.add_argument("--es", action="store_true", help="also ES (cross-market features)")
    s = sub.add_parser("synth")
    s.add_argument("--start", default="2014-01-01")
    s.add_argument("--end", default="2024-12-31")
    s = sub.add_parser("build")
    s.add_argument("--no-cache", action="store_true")
    s = sub.add_parser("evaluate")
    s.add_argument("--models", default="baseline,linear,lgbm")
    s.add_argument("--first-test-year", type=int)
    s.add_argument("--holdout-year", type=int)
    s.add_argument("--holdout", action="store_true")
    s = sub.add_parser("export")
    s.add_argument("--holdout-year", type=int)
    a = p.parse_args(argv)
    cfg = _cfg(a)

    if a.cmd == "cost":
        from .data_databento import estimate_cost
        print(f"NQ ohlcv-1m {cfg.start} -> {cfg.end or 'today'}: ${estimate_cost(cfg):,.2f}")
        if a.es:
            print(f"ES ohlcv-1m: ${estimate_cost(cfg, cfg.es_symbol):,.2f}")
    elif a.cmd == "fetch":
        from .data_databento import fetch_ohlcv
        fetch_ohlcv(cfg)
        if a.es:
            fetch_ohlcv(cfg, cfg.es_symbol)
    elif a.cmd == "synth":
        from .synthetic import generate_bars
        bars, ev = generate_bars(a.start, a.end)
        cfg.raw_dir.mkdir(parents=True, exist_ok=True)
        cfg.external_dir.mkdir(parents=True, exist_ok=True)
        for y, g in bars.groupby(bars.index.year):
            g.to_parquet(cfg.raw_dir / f"nq_ohlcv1m_{y}.parquet")
        ev.to_csv(cfg.external_dir / "events.csv", index=False)
        print(f"wrote {len(bars):,} synthetic bars to {cfg.raw_dir} (NOT real data)")
    elif a.cmd == "build":
        from .dataset import build
        ds = build(cfg, use_cache=not a.no_cache)
        print(f"{len(ds.days):,} days, {len(ds.cp):,} checkpoint rows, {ds.feats.shape[1]} day features")
    elif a.cmd == "evaluate":
        from .dataset import build
        from .evaluate import walk_forward
        ds = build(cfg)
        walk_forward(ds, cfg, tuple(a.models.split(",")), holdout=a.holdout)
    elif a.cmd == "export":
        from .dataset import build
        from .export_pine import export
        export(build(cfg), cfg)


if __name__ == "__main__":
    main()
