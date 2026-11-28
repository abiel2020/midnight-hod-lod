"""Walk-forward evaluation: train on years < Y-1, calibrate on Y-1, test on Y.

Outputs (outputs/run_<timestamp>/):
  predictions.parquet   every test (day, checkpoint, model, side) with raw and conformal zones
  metrics.csv           coverage / width / pinball / target-box hit rate per model x checkpoint x side
  classifiers.csv       Brier scores for "already in" and "HOD before LOD"
  summary.md            the headline table
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .config import Config
from .dataset import Dataset
from .features import base_feature_cols
from .models.classifiers import CalibratedLogit, brier
from .models.conformal import CQR
from .models.har import HARRange
from .models.quantile import EmpiricalQuantiles, LGBMQuantile, LinearQuantile, pinball
from .models.regime_hmm import RegimeHMM

ALL_MODELS = ("baseline", "linear", "lgbm")
CORE = ["atr14", "har_d", "har_w", "har_m", "atr_ratio", "prior_range_atr", "on_range_atr"]


# ------------------------------------------------------------------ fold preparation
def prepare_fold(ds: Dataset, cfg: Config, train_end: int, feature_whitelist: list[str] | None = None):
    """Fit fold-level HMM + HAR on years <= train_end and attach their outputs to cp."""
    ss = ds.sess_series
    hmm = RegimeHMM(cfg.hmm_states, cfg.seed).fit(ss[ss.index.year <= train_end].dropna(subset=["log_range"]))
    probs = hmm.filter_next(ss).shift(1)  # row d = P(state at session d | sessions < d)

    d0 = ds.cp[ds.cp["cp_hour"] == ds.cp["cp_hour"].min()].set_index("date")
    rng = ds.days["hod"] - ds.days["lod"]
    tr = (d0.index.year <= train_end) & d0[CORE].notna().all(1).to_numpy()
    tr &= ~ds.days.reindex(d0.index)["roll_day"].to_numpy()
    har = HARRange().fit(d0[tr], rng.reindex(d0.index)[tr])
    scale = pd.Series(har.predict_points(d0), index=d0.index)

    cp = ds.cp.copy()
    cp["scale"] = cp["date"].map(scale)
    cp["log_har_scale"] = np.log(cp["scale"])
    for c in probs.columns:
        cp[c] = cp["date"].map(probs[c])
    ok = cp[CORE + ["scale"]].notna().all(1) & np.isfinite(cp["scale"])
    ok &= cp["roll_day"] == 0
    if cfg.drop_half_days:
        ok &= ~cp["half_day"].astype(bool)
    cp = cp[ok].sort_values(["date", "cp_hour"]).reset_index(drop=True)

    cols = base_feature_cols(cp) + ["log_har_scale"] + list(probs.columns)
    cols = [c for c in dict.fromkeys(cols) if c not in ("scale",)]
    if feature_whitelist is not None:
        cols = [c for c in cols if c in feature_whitelist]
    return cp, cols, har, hmm


def _impute(train: pd.DataFrame, *others: pd.DataFrame):
    med = train.median(numeric_only=True)
    return [train.fillna(med).fillna(0.0)] + [o.fillna(med).fillna(0.0) for o in others]


def _make(name: str, cfg: Config):
    taus = (cfg.q_lo, cfg.q_mid, cfg.q_hi)
    if name == "baseline":
        return EmpiricalQuantiles(taus)
    if name == "linear":
        return LinearQuantile(taus, cfg.l1_alpha)
    if name == "lgbm":
        return LGBMQuantile(taus, cfg.lgbm_params, cfg.seed)
    raise ValueError(name)


# ------------------------------------------------------------------ one fold
def run_fold(ds: Dataset, cfg: Config, train_end: int, cal_year: int, test_years: list[int],
             models=ALL_MODELS, verbose: bool = True):
    cp, cols, _, _ = prepare_fold(ds, cfg, train_end)
    yr = cp["year"]
    preds, cls_rows = [], []
    alpha = 1 - cfg.coverage
    for h in cfg.checkpoint_hours:
        sub = cp[cp["cp_hour"] == h]
        tr, ca, te = sub[yr[sub.index] <= train_end], sub[yr[sub.index] == cal_year], sub[yr[sub.index].isin(test_years)]
        if len(tr) < 200 or len(ca) < 50 or len(te) == 0:
            continue
        Xtr, Xca, Xte = _impute(tr[cols], ca[cols], te[cols])
        for side in ("up", "dn"):
            ypts = {k: f[f"rem_{side}_pts"].to_numpy() for k, f in (("tr", tr), ("ca", ca), ("te", te))}
            for name in models:
                sc_col = "atr14" if name == "baseline" else "scale"
                sc = {k: f[sc_col].to_numpy() for k, f in (("tr", tr), ("ca", ca), ("te", te))}
                m = _make(name, cfg).fit(Xtr, ypts["tr"] / sc["tr"])
                Pca = m.predict(Xca) * sc["ca"][:, None]
                Pte = m.predict(Xte) * sc["te"][:, None]
                cqr = CQR(alpha, cfg.aci_gamma).calibrate(ypts["ca"], Pca[:, 0], Pca[:, 2])
                lo, hi = cqr.apply_online(ypts["te"], Pte[:, 0], Pte[:, 2])
                preds.append(pd.DataFrame({
                    "date": te["date"].to_numpy(), "cp_hour": h, "model": name, "side": side,
                    "y": ypts["te"], "lo_raw": Pte[:, 0], "mid": Pte[:, 1], "hi_raw": Pte[:, 2],
                    "lo": lo, "hi": hi, "test_year": te["year"].to_numpy(),
                }))
        # classifiers
        half = cfg.box_points / 2
        targets = {"up_in": tr["rem_up_pts"] <= half, "dn_in": tr["rem_dn_pts"] <= half, "hod_first": tr["hod_first"] > 0}
        for tname in targets:
            def tgt(f):
                return {"up_in": f["rem_up_pts"] <= half, "dn_in": f["rem_dn_pts"] <= half,
                        "hod_first": f["hod_first"] > 0}[tname].to_numpy(int)
            clf = CalibratedLogit().fit(Xtr, tgt(tr)).calibrate(Xca, tgt(ca))
            p = clf.predict_proba(Xte)
            yt = tgt(te)
            cls_rows.append({"cp_hour": h, "target": tname, "test_years": str(test_years), "n": len(yt),
                             "brier": brier(p, yt), "brier_base_rate": brier(np.full(len(yt), tgt(tr).mean()), yt),
                             "mean_p": float(p.mean()), "hit_rate": float(yt.mean())})
        if verbose:
            print(f"    checkpoint {h:02d}:00 done ({len(te)} test days)")
    return (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()), pd.DataFrame(cls_rows)


# ------------------------------------------------------------------ metrics
def metrics(pred: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    half = cfg.box_points / 2

    def agg(g):
        y = g["y"].to_numpy()
        return pd.Series({
            "n": len(g),
            "coverage": float(np.mean((g["lo"] <= y) & (y <= g["hi"]))),
            "coverage_raw": float(np.mean((g["lo_raw"] <= y) & (y <= g["hi_raw"]))),
            "width_pts": float(np.mean(g["hi"] - g["lo"])),
            "width_raw_pts": float(np.mean(g["hi_raw"] - g["lo_raw"])),
            "pinball_mid_pts": pinball(y, g["mid"].to_numpy(), cfg.q_mid),
            "box_hit": float(np.mean(np.abs(y - g["mid"]) <= half)),
            "median_y_pts": float(np.median(y)),
        })

    m = pred.groupby(["model", "cp_hour", "side"]).apply(agg, include_groups=False).reset_index()
    base = m[m["model"] == "baseline"].set_index(["cp_hour", "side"])["width_pts"]
    m["width_vs_baseline"] = m.apply(lambda r: r["width_pts"] / base.get((r["cp_hour"], r["side"]), np.nan) - 1, axis=1)
    return m


def summary_md(m: pd.DataFrame, cls: pd.DataFrame, cfg: Config, title: str) -> str:
    lines = [f"# {title}", "",
             f"Zone = {int(cfg.q_lo*100)}th-{int(cfg.q_hi*100)}th percentile after conformal calibration "
             f"(target coverage {cfg.coverage:.0%}). Width in NQ points. Box hit = final extreme within "
             f"±{cfg.box_points/2:g} pts of the median target.", ""]
    for side, label in (("up", "HOD"), ("dn", "LOD")):
        lines += [f"## {label}", "", "| Checkpoint | Model | Coverage | Width (pts) | vs baseline | Box hit | Days |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for _, r in m[m["side"] == side].sort_values(["cp_hour", "model"]).iterrows():
            lines.append(f"| {int(r.cp_hour):02d}:00 | {r.model} | {r.coverage:.1%} | {r.width_pts:,.0f} | "
                         f"{r.width_vs_baseline:+.1%} | {r.box_hit:.1%} | {int(r.n)} |")
        lines.append("")
    if len(cls):
        c = cls.groupby(["target", "cp_hour"])[["brier", "brier_base_rate"]].mean().reset_index()
        lines += ["## Classifiers (lower Brier is better; base rate = always predict the average)", "",
                  "| Target | Checkpoint | Brier | Base-rate Brier |", "| --- | --- | --- | --- |"]
        for _, r in c.iterrows():
            lines.append(f"| {r.target} | {int(r.cp_hour):02d}:00 | {r.brier:.4f} | {r.brier_base_rate:.4f} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ driver
def walk_forward(ds: Dataset, cfg: Config, models=ALL_MODELS, holdout: bool = False):
    years = sorted(ds.cp["year"].unique())
    if holdout:
        folds = [(cfg.holdout_year - 2, cfg.holdout_year - 1, [y for y in years if y >= cfg.holdout_year])]
        title = f"Holdout {cfg.holdout_year}+ (opened once)"
    else:
        folds = [(y - 2, y - 1, [y]) for y in years if cfg.first_test_year <= y < cfg.holdout_year]
        title = "Walk-forward validation"
    all_p, all_c = [], []
    for train_end, cal, test in folds:
        print(f"fold: train <= {train_end}, calibrate {cal}, test {test}")
        p, c = run_fold(ds, cfg, train_end, cal, test, models)
        all_p.append(p)
        all_c.append(c)
    pred = pd.concat(all_p, ignore_index=True)
    cls = pd.concat(all_c, ignore_index=True)
    m = metrics(pred, cfg)
    out = cfg.out_dir / f"run_{'holdout' if holdout else 'wf'}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out / "predictions.parquet")
    m.to_csv(out / "metrics.csv", index=False)
    cls.to_csv(out / "classifiers.csv", index=False)
    (out / "summary.md").write_text(summary_md(m, cls, cfg, title))
    print(f"\nresults: {out}")
    return m, cls, out
