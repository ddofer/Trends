"""Forecasters. Each returns log-share forecasts, shape (items, horizons, quantiles), using data up to `origin` only."""
import numpy as np

from features import HORIZON, make_features

QUANTILES = [0.1, 0.5, 0.9]
SERIES_SOURCES = ["review", "grant", "patent", "parent", "parentgrant", "neighbour", "text", "pubmed"]
NEW_SOURCES = ["cite", "fresh", "impact", "partner", "spread", "allgrant", "team", "abroad", "reading", "preprint",
               "money"]


def no_change(panel, origin, idx, **_):
    last = panel.y[idx, panel.col(origin)]
    return np.repeat(last[:, None], HORIZON, 1)[..., None]


def statistical(panel, origin, idx, name="AutoTheta", **_):
    """AutoETS and AutoTheta from statsforecast, one model per topic."""
    import pandas as pd
    import statsforecast.models as sfm
    from statsforecast import StatsForecast

    t = panel.col(origin)
    hist = panel.y[idx, max(0, t - 29) : t + 1]
    n, w = hist.shape
    df = pd.DataFrame({"unique_id": np.repeat(np.arange(n), w), "ds": np.tile(np.arange(w), n), "y": hist.ravel()})
    out = StatsForecast([getattr(sfm, name)(season_length=1)], freq=1, n_jobs=8).forecast(df=df, h=HORIZON)
    return out.sort_values(["unique_id", "ds"])[name].to_numpy().reshape(n, HORIZON)[..., None]


# ---- Gradient boosting on change from the origin, trained across all topics and past origins ----

def select(columns, sources):
    """Own history is always used; every other source must be asked for by name."""
    return [c for c in columns if (p := c.split("_")[0]) == "own" or p in sources]


def expected_change(panel, t, idx, transform):
    """Baseline the model corrects: nothing, the field's recent drift, or the topic's own damped trend."""
    if transform in ("growth", "raw"):
        return np.zeros((len(idx), HORIZON))
    s = panel.series["parent_field"] if transform == "minus_field" else panel.y
    drift = (s[idx, t] - s[idx, max(0, t - 5)]) / min(5, t)
    damp = np.cumsum(0.8 ** np.arange(1, HORIZON + 1))
    return drift[:, None] * damp[None, :]


def boosting(panel, origin, idx, sources=tuple(SERIES_SOURCES), transform="growth", first_origin=1990, train_idx=None,
             active=None, iterations=1500, depth=7, rate=0.05, l2=5, loss="RMSE", centre=False, decay=1.0,
             foundation=None, bags=1, column_share=1.0, learner="catboost", horizons=range(1, HORIZON + 1), seed=0,
             cache=None, **_):
    """One CatBoost model per horizon.

    centre: express features and target relative to the typical topic that year, so the model compares topics
        with each other instead of learning what each calendar year looked like.
    decay: weight of each training origin relative to the next one; below 1 favours recent years.
    foundation: {origin: Chronos-2 forecasts}, used as extra features.
    bags, column_share: average several models, each seeing a random share of the features.
    """
    from catboost import CatBoostRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    t = panel.col(origin)
    cache = {} if cache is None else cache

    def fit(X, y, w, bag):
        if learner == "ridge":
            steps = make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(np.logspace(1, 6, 11)))
            return steps.fit(X, y, ridgecv__sample_weight=w)
        return CatBoostRegressor(
            iterations=iterations, learning_rate=rate, depth=depth, l2_leaf_reg=l2, loss_function=loss, task_type="GPU",
            devices="0", random_seed=seed + bag, verbose=False, allow_writing_files=False,
        ).fit(X, y, sample_weight=w)

    def rows(year):
        if year not in cache:
            cache[year] = make_features(panel, year)
        x = cache[year]
        x = x.select(select(x.columns, sources)).to_numpy()
        if foundation is not None:
            f = foundation[year] - panel.y[:, panel.col(year)][:, None, None]
            f = np.concatenate([f[..., 1], (f[..., 2] - f[..., 0])], axis=1)  # median path and spread
            x = np.hstack([x, f.astype(np.float32)])
        return x - np.nanmedian(x[active[year]], axis=0) if centre else x

    out = np.full((len(idx), HORIZON, 1), np.nan)
    X_new = rows(origin)[idx]
    scale_new = panel.y[idx, t][:, None] + expected_change(panel, t, idx, transform)
    for h in horizons:
        X, y, w, shifts = [], [], [], []
        for year in range(first_origin, origin - h + 1):  # targets end at the origin
            s = panel.col(year)
            use = np.flatnonzero(active[year] & train_idx)
            X.append(rows(year)[use])
            if transform == "raw":  # the paper's target: popularity itself, not its change
                y.append(np.exp(panel.y[use, s + h]))
            else:
                y.append(panel.y[use, s + h] - panel.y[use, s] - expected_change(panel, s, use, transform)[:, h - 1])
            shifts.append(np.median(y[-1]) if centre else 0.0)
            y[-1] = y[-1] - shifts[-1]
            w.append(np.full(len(use), decay ** (origin - h - year)))
        X, y, w = np.concatenate(X), np.concatenate(y), np.concatenate(w)
        p = np.full(len(idx), np.mean(shifts[-5:]))  # add back the typical shift of recent years
        for bag in range(bags):
            columns = np.random.default_rng([seed, h, bag]).permutation(X.shape[1])
            columns = np.sort(columns[: max(1, round(column_share * X.shape[1]))])
            p += fit(X[:, columns], y, w, bag).predict(X_new[:, columns]) / bags
        out[:, h - 1, 0] = np.log(np.maximum(p, 1e-2)) if transform == "raw" else scale_new[:, h - 1] + p
    return out


# ---- Chronos-2 time-series foundation model ----

def chronos_inputs(panel, idx, end, sources=(), start=0):
    """Target history plus past-only companion series; leading years with no papers are dropped."""
    names = [n for n in panel.series if n.split("_")[0] in sources]
    items = []
    for i in idx:
        seen = np.flatnonzero(panel.papers[i, : end + 1] > 0)
        a = max(start, min(seen[0] if len(seen) else 0, end - 9))
        item = {"target": panel.y[i, a : end + 1].astype(np.float32)}
        if names:
            item["past_covariates"] = {n: panel.series[n][i, a : end + 1].astype(np.float32) for n in names}
        items.append(item)
    return items


def load_chronos(path="amazon/chronos-2"):
    import torch
    from chronos import BaseChronosPipeline  # picks Chronos-2 or Chronos-3 from the checkpoint

    return BaseChronosPipeline.from_pretrained(path, device_map="cuda" if torch.cuda.is_available() else "cpu")


def chronos(panel, origin, idx, pipe=None, sources=(), batch_size=1024, **_):
    q, _ = pipe.predict_quantiles(
        chronos_inputs(panel, idx, panel.col(origin), sources), prediction_length=HORIZON,
        quantile_levels=QUANTILES, batch_size=batch_size,
    )
    return np.stack([x[0].float().cpu().numpy() for x in q])


def finetune_chronos(panel, origin, train_idx, sources=(), steps=1000, lr=1e-5, mode="lora", batch_size=256, out=None,
                     base="amazon/chronos-2"):
    """Fine-tune on histories that stop at the origin, so later years are never seen."""
    return load_chronos(base).fit(
        chronos_inputs(panel, train_idx, panel.col(origin), sources), prediction_length=HORIZON, finetune_mode=mode,
        learning_rate=lr, num_steps=steps, batch_size=batch_size, min_past=10, output_dir=out,
        remove_printer_callback=True,
    )


def foundation_features(panel, origins, active, sources=(), path=None):
    """Chronos-2 forecasts at each past origin, so boosting can learn when to trust them. Cached on disk."""
    if path is not None and path.exists():
        saved = np.load(path)
        if all(str(o) in saved for o in origins) and saved[str(origins[0])].shape[0] == len(panel.items):
            return {o: saved[str(o)] for o in origins}
    pipe, out = load_chronos(), {}
    for o in origins:
        idx = np.flatnonzero(active[o])
        out[o] = np.full((len(panel.items), HORIZON, len(QUANTILES)), np.nan, dtype=np.float32)
        out[o][idx] = chronos(panel, o, idx, pipe=pipe, sources=sources)
    if path is not None:
        np.savez(path, **{str(o): v for o, v in out.items()})
    return out
