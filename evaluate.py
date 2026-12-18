"""Rolling-origin backtest: forecast the years after each origin T with data up to T, then score on what happened."""
import zlib

import numpy as np
import polars as pl
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error

from features import HORIZON, eligible

TUNE_UNTIL = 2014  # choices never see an outcome after this year
TUNE_ORIGINS = [2004, 2006, 2008]  # last target 2014; every modelling choice is made here
TEST_ORIGINS = [2015, 2016, 2017, 2018]  # last target 2024; never used for modelling choices
NEW_ORIGINS = [2019, 2020]  # last target 2025, a year no earlier version of this project was scored on


def holdout_mask(panel, share=0.2):
    """Topics that global models never train on, to measure accuracy on new queries. Fixed by name, not position."""
    names = (panel.items["kind"] + ":" + panel.items["key"]).to_list()
    return np.array([zlib.crc32(n.encode()) % 1000 < 1000 * share for n in names])


def backtest(panel, forecaster, origins, until=None, **kwargs):
    """Long table of forecasts and outcomes, up to the year `until`, for topics active at each origin."""
    until = panel.years[-1] if until is None else until
    frames = []
    for origin in origins:
        idx = np.flatnonzero(eligible(panel, origin))
        p = forecaster(panel, origin, idx, **kwargs).astype(np.float64)
        t = panel.col(origin)
        for h in range(1, min(HORIZON, until - origin) + 1):
            d = {"item": idx, "origin": origin, "h": h, "last": panel.y[idx, t], "actual": panel.y[idx, t + h]}
            d["pred"] = p[:, h - 1, p.shape[2] // 2]
            if p.shape[2] == 3:
                d |= {"low": p[:, h - 1, 0], "high": p[:, h - 1, 2]}
            frames.append(pl.DataFrame(d))
    return pl.concat(frames)


def metrics(d):
    """Scores on popularity per 100,000 papers, as in the paper, plus scale-free scores on log change."""
    share, pred = np.exp(d["actual"].to_numpy()), np.exp(d["pred"].to_numpy())
    change, forecast = (d["actual"] - d["last"]).to_numpy(), (d["pred"] - d["last"]).to_numpy()
    out = {
        "n": len(d),
        "MAE": mean_absolute_error(share, pred),
        "MedAE": median_absolute_error(share, pred),
        "RMSE": root_mean_squared_error(share, pred),
        "R2": r2_score(share, pred),
        "MAPE": 100 * np.mean(np.abs(pred / share - 1)),
        "MedAPE": 100 * np.median(np.abs(pred / share - 1)),
        "log_MAE": np.abs(change - forecast).mean(),
        "growth_R2": r2_score(change, forecast),
        "direction": np.mean((forecast > 0) == (change > 0)),
    }
    if "low" in d.columns:
        out["cover80"] = ((d["actual"] >= d["low"]) & (d["actual"] <= d["high"])).mean()
    return out


def scoreboard(results, h=5, mask=None):
    rows = []
    for name, d in results.items():
        d = d.filter(pl.col("h") == h)
        if mask is not None:
            d = d.filter(pl.Series(mask[d["item"].to_numpy()]))
        rows.append({"model": name, **metrics(d)})
    return pl.DataFrame(rows, infer_schema_length=None).sort("log_MAE")


def improvement(new, old, h=5, mask=None, draws=2000, seed=0):
    """Percent reduction in error against `old`, with a 95% interval from resampling whole topics."""
    d = new.filter(pl.col("h") == h).join(old.filter(pl.col("h") == h), on=["item", "origin"], suffix="_old")
    if mask is not None:
        d = d.filter(pl.Series(mask[d["item"].to_numpy()]))
    e = d.select(
        "item",
        log_new=(pl.col("pred") - pl.col("actual")).abs(), log_old=(pl.col("pred_old") - pl.col("actual")).abs(),
        raw_new=(pl.col("pred").exp() - pl.col("actual").exp()).abs(),
        raw_old=(pl.col("pred_old").exp() - pl.col("actual").exp()).abs(),
    ).group_by("item", maintain_order=True).sum().drop("item").to_numpy()
    w = np.random.default_rng(seed).multinomial(len(e), np.full(len(e), 1 / len(e)), size=draws) @ e

    def gain(s):
        return 100 * (1 - np.stack([s[..., 0] / s[..., 1], s[..., 2] / s[..., 3]], -1))

    point, (lo, hi) = gain(e.sum(0)), np.percentile(gain(w), [2.5, 97.5], axis=0)
    return {m: (round(point[i], 1), round(lo[i], 1), round(hi[i], 1)) for i, m in enumerate(("log_MAE", "MAE"))}
