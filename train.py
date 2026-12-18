"""Final model: score it on the test origins, then forecast every topic ten years ahead.

    python train.py test        # final and reference models on origins 2015-2020
    python train.py report      # tables from the saved test forecasts
    python train.py forecast    # data/forecasts.parquet, from the last complete year
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

import models as M
from evaluate import NEW_ORIGINS, TEST_ORIGINS, backtest, holdout_mask, improvement, scoreboard
from features import DATA, HORIZON, LAST, eligible, load_panel

OUT = Path(__file__).parent / "results"
NAME = "SciTrends v3"
V2_SETS = [("grant", "parentgrant"), tuple(s for s in M.SERIES_SOURCES if s != "pubmed")]
SOURCES = (*V2_SETS[1], *M.NEW_SOURCES)


def scitrends(panel, origin, idx, active, train_idx, cache=None):
    """One network for all ten years, trained on every topic with at least about three papers a year."""
    from net import network

    smaller = {y: eligible(panel, y, mean_papers=3) for y in active}
    return network(panel, origin, idx, active, train_idx, sources=SOURCES, train_active=smaller, cache=cache)


def version2(panel, origin, idx, **kwargs):
    """The previous model: the average of two CatBoost sets, one model per year ahead."""
    return np.mean([M.boosting(panel, origin, idx, sources=s, centre=True, **kwargs) for s in V2_SETS], axis=0)


def test():
    panel = load_panel()
    active = {y: eligible(panel, y) for y in range(1985, LAST + 1)}
    common = {"active": active, "train_idx": ~holdout_mask(panel), "cache": {}}

    def save(label, forecaster, **kwargs):
        d = backtest(panel, forecaster, TEST_ORIGINS + NEW_ORIGINS, **kwargs).filter(pl.col("pred").is_not_nan())
        d.with_columns(model=pl.lit(label)).write_parquet(OUT / f"test_{label.replace(' ', '_')}.parquet")
        print(f"saved {label}", flush=True)

    save("No change", M.no_change)
    save(NAME, scitrends, **common)
    save("SciTrends v2", version2, horizons=[1, 3, 5], **common)
    save("Chronos-3", M.chronos, pipe=M.load_chronos("amazon/chronos-3-base"))


def report():
    panel = load_panel(embeddings=False)
    results = {(d := pl.read_parquet(f))["model"][0]: d for f in sorted(OUT.glob("test_*.parquet"))}
    new = {k: d.filter(pl.col("origin").is_in(NEW_ORIGINS)) for k, d in results.items()}
    old = {k: d.filter(pl.col("origin").is_in(TEST_ORIGINS)) for k, d in results.items()}
    domain = panel.items["domain"].fill_null("?").to_numpy()
    everything = np.ones(len(domain), bool)
    groups = {"all topics": everything, "paper topics": panel.items["paper"].to_numpy(),
              "unseen topics": holdout_mask(panel)}
    groups |= {d: domain == d for d in np.unique(domain) if d != "?"}
    tables, gains = [], []
    for period, scored in (("from 2015-2018", old), ("from 2019-2020", new)):
        for group, mask in groups.items():
            for h in (1, 3, 5, 8, 10):
                has = {k: d for k, d in scored.items() if h in d["h"].unique()}
                if has:
                    tables.append(scoreboard(has, h, mask).select(
                        pl.lit(period).alias("period"), pl.lit(group).alias("topics"), pl.lit(h).alias("h"), pl.all()))
            for other in scored:
                if other != NAME:
                    g = improvement(scored[NAME], scored[other], 5, mask)
                    gains.append({"period": period, "topics": group, "against": other} | {
                        f"{m}_{part}": float(v) for m, vs in g.items()
                        for part, v in zip(("gain", "low", "high"), vs)})
    scores, gains = pl.concat(tables, how="diagonal"), pl.DataFrame(gains)
    scores.write_csv(OUT / "test_scores.csv", float_precision=4)
    gains.write_csv(OUT / "test_gains.csv", float_precision=1)
    with pl.Config(tbl_formatting="ASCII_FULL_CONDENSED", tbl_rows=80, tbl_cols=14, tbl_width_chars=180,
                   float_precision=4):
        print(scores.filter(pl.col("h") == 5))
        print(scores.filter(pl.col("topics") == "all topics", pl.col("h") != 5))
        print(gains)


def forecast():
    """Train on every topic and all outcomes to date, then forecast from the last complete year."""
    panel = load_panel()
    active = {y: eligible(panel, y) for y in range(1985, LAST + 1)}
    idx = np.flatnonzero(active[LAST])
    p = scitrends(panel, LAST, idx, active, np.ones(len(panel.items), bool))
    items = panel.items[idx].select("kind", "key", "name", "topic", "subfield", "field", "domain")
    now = {"share_now": np.exp(panel.y[idx, panel.col(LAST)]), "papers_now": panel.papers[idx, panel.col(LAST)]}
    frames = [
        items.with_columns(year=pl.lit(LAST + h), low=np.exp(p[:, h - 1, 0]), share=np.exp(p[:, h - 1, 1]),
                           high=np.exp(p[:, h - 1, 2]), **now)
        for h in range(1, HORIZON + 1)
    ]
    pl.concat(frames).write_parquet(DATA / "forecasts.parquet", compression="zstd")
    print(f"forecast {len(idx):,} topics for {LAST + 1}-{LAST + HORIZON}")


if __name__ == "__main__":
    {"test": test, "report": report, "forecast": forecast}[sys.argv[1]]()
