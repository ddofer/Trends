"""Model selection on the tuning origins only. Usage: python experiments.py <stage>, with the stages in `configs`."""
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

import models as M
from evaluate import TUNE_ORIGINS, TUNE_UNTIL, backtest, holdout_mask, scoreboard
from features import LAST, eligible, load_panel

OUT = Path(__file__).parent / "results"
GROUPS = {
    "patents": ("patent",), "reviews, preprints": ("review", "preprint"), "field interest": ("parent",),
    "grants and money": ("grant", "allgrant", "money", "parentgrant"), "similar topics": ("neighbour",),
    "text embedding": ("text",), "citations": ("cite", "fresh", "impact"), "companies, spread": ("partner", "spread"),
    "teams, reach, references": ("team", "abroad", "reading"),
}
ALL = tuple(M.SERIES_SOURCES)
FINETUNES = [
    ((), "lora", 1e-4, 1000), ((), "full", 1e-5, 1000), ((), "full", 1e-5, 3000), (ALL, "full", 1e-5, 1000),
]
TEXT_MODELS = [
    "BAAI/bge-small-en-v1.5", "NeuML/bioclinical-modernbert-base-embeddings",
    "OpenMed/GTE-ModernBERT-Biomedical-Embedding-Base-v1", "allenai/specter3-base",
]
V2 = tuple(s for s in ALL if s != "pubmed")
PAPER_LIKE = dict(sources=("review", "patent", "text"), transform="raw")


def configs(stage, panel, active, train_idx):
    boost = dict(active=active, train_idx=train_idx, horizons=[5], cache={})
    if stage == "baselines":
        yield "No change", M.no_change, {}
        yield "AutoETS", M.statistical, dict(name="AutoETS")
        yield "AutoTheta", M.statistical, dict(name="AutoTheta")
    if stage == "boosting":
        yield "Paper-style CatBoost (raw target)", M.boosting, boost | PAPER_LIKE
        for transform in ("growth", "minus_field", "minus_trend"):
            yield f"Boosting own | {transform}", M.boosting, boost | dict(sources=(), transform=transform)
        for s in M.SERIES_SOURCES:
            yield f"Boosting own + {s}", M.boosting, boost | dict(sources=(s,))
        yield "Boosting all", M.boosting, boost
        yield "Boosting all | minus_field", M.boosting, boost | dict(transform="minus_field")
        yield "Boosting all | MAE loss", M.boosting, boost | dict(loss="MAE")
    if stage == "bagged":
        most = boost | dict(sources=tuple(x for x in ALL if x != "pubmed"), centre=True)
        own = M.foundation_features(panel, range(1990, max(TUNE_ORIGINS) + 1), active, path=OUT / "chronos_own.npz")
        yield "Ridge | centred", M.boosting, most | dict(learner="ridge")
        yield "First origin 1985 | centred", M.boosting, most | dict(first_origin=1985)
        for share in (0.5, 0.25):
            yield f"8 bags, {share:.0%} of features", M.boosting, most | dict(bags=8, column_share=share)
        yield "8 bags, 50% of features, MAE loss", M.boosting, most | dict(bags=8, column_share=0.5, loss="MAE")
        yield "8 bags, 50% of features + Chronos", M.boosting, most | dict(bags=8, column_share=0.5, foundation=own)
        yield "8 bags, 25% of features + Chronos", M.boosting, most | dict(bags=8, column_share=0.25, foundation=own)
    if stage == "robust":
        yield "Own+grant", M.boosting, boost | dict(sources=("grant", "parentgrant"))
        yield "Own+grant | centred", M.boosting, boost | dict(sources=("grant", "parentgrant"), centre=True)
        yield "All | centred", M.boosting, boost | dict(centre=True)
        for s in M.SERIES_SOURCES:
            yield f"All but {s} | centred", M.boosting, boost | dict(
                sources=tuple(x for x in ALL if x != s), centre=True)
        light = boost | dict(centre=True, iterations=600, rate=0.03, depth=6, l2=30)
        yield "All | centred, regularised", M.boosting, light
        yield "All | centred, regularised, decay 0.9", M.boosting, light | dict(decay=0.9)
        own = M.foundation_features(panel, range(1990, max(TUNE_ORIGINS) + 1), active, path=OUT / "chronos_own.npz")
        yield "Own+grant + Chronos | centred", M.boosting, boost | dict(
            sources=("grant", "parentgrant"), centre=True, foundation=own)
        yield "All + Chronos | centred", M.boosting, boost | dict(centre=True, foundation=own)
        yield "All + Chronos | centred, regularised", M.boosting, light | dict(foundation=own)
    if stage == "signals":
        boost |= dict(centre=True)
        yield "v2 signals", M.boosting, boost | dict(sources=V2)
        for s in M.NEW_SOURCES:
            yield f"v2 signals + {s}", M.boosting, boost | dict(sources=(*V2, s))
        yield "v2 signals + all new", M.boosting, boost | dict(sources=(*V2, *M.NEW_SOURCES))
        yield "Own+grant", M.boosting, boost | dict(sources=("grant", "parentgrant"))
        yield "Own+grant + all new", M.boosting, boost | dict(sources=("grant", "parentgrant", *M.NEW_SOURCES))
    if stage == "nets":
        from net import network

        joint = dict(active=active, train_idx=train_idx, cache=boost["cache"])
        full = (*V2, *M.NEW_SOURCES)
        yield "TabM, v2 signals", network, joint | dict(sources=V2)
        yield "TabM, all signals", network, joint | dict(sources=full)
        yield "TabM, all signals + more text", network, joint | dict(sources=(*full, "textmore"))
        yield "Chronos-3 mini fine-tuned + TabM, all signals", network, joint | dict(
            sources=full, encoder="amazon/chronos-3-mini", epochs=3, batch=1024, lr=1e-3)
    if stage == "groups":  # leave one group of signals out at a time
        from net import network

        full = (*V2, *M.NEW_SOURCES)
        smaller = {y: eligible(panel, y, mean_papers=3) for y in active}
        joint = dict(active=active, train_idx=train_idx, cache={}, train_active=smaller)
        yield "All signals", network, joint | dict(sources=full)
        for name, group in GROUPS.items():
            yield f"Without {name}", network, joint | dict(sources=tuple(s for s in full if s not in group))
        yield "Own history only", network, joint | dict(sources=())
    if stage == "chronos3":
        pipe = M.load_chronos("amazon/chronos-3-base")
        yield "Chronos-3 own", M.chronos, dict(pipe=pipe)
        yield "Chronos-3 own + citations, grants", M.chronos, dict(pipe=pipe, sources=("fresh", "grant"))
    if stage == "chronos":
        pipe = M.load_chronos()
        yield "Chronos-2 own", M.chronos, dict(pipe=pipe)
        for s in ("review", "grant", "patent", "parent", "parentgrant", "neighbour"):
            yield f"Chronos-2 own + {s}", M.chronos, dict(pipe=pipe, sources=(s,))
        yield "Chronos-2 all", M.chronos, dict(pipe=pipe, sources=tuple(M.SERIES_SOURCES))
    if stage == "finetune":
        # Fine-tune once on data up to the first origin, then reuse: later origins only lengthen the input history.
        first = TUNE_ORIGINS[0]
        topics = np.flatnonzero(active[first] & train_idx)
        for sources, mode, lr, steps in FINETUNES:
            pipe = M.finetune_chronos(panel, first, topics, sources, steps, lr, mode, out=OUT / "chronos_tune")
            label = f"Chronos-2 tuned {mode} {lr:g} x{steps} + {','.join(sources) or 'own'}"
            yield label, M.chronos, dict(pipe=pipe, sources=sources)


def compare_data(core_counts):
    """Does more training data help? Every row is scored on the topics of the smaller vocabulary in `core_counts`."""
    from net import network

    panel = load_panel()
    small = pl.read_parquet(core_counts, columns=["kind", "key"]).unique().with_columns(core=pl.lit(True))
    core = panel.items.join(small, on=["kind", "key"], how="left", maintain_order="left")["core"].fill_null(False)
    core, new_topic = core.to_numpy(), holdout_mask(panel)
    active = {y: eligible(panel, y) for y in range(1980 + 4, LAST + 1)}
    smaller = {y: eligible(panel, y, mean_papers=3) for y in active}
    print(f"{len(core):,} series, {core.sum():,} core; active in 2008: {active[2008].sum():,}", flush=True)
    full = (*V2, *M.NEW_SOURCES)
    base = dict(active=active, train_idx=~new_topic, sources=full, cache={}, train_active=smaller)
    results = {}
    for name, options in {
        "core topics": dict(train_idx=~new_topic & core),
        "all topics": {},
        "all topics, no grant money": dict(sources=tuple(s for s in full if s != "money")),
    }.items():
        d = backtest(panel, network, TUNE_ORIGINS, until=TUNE_UNTIL, **base | options)
        results[name] = d
        domain = panel.items["domain"].fill_null("?").to_numpy()
        groups = {"core": core, "core, unseen": core & new_topic, "added": ~core}
        groups |= {f"core, {g}": core & (domain == g) for g in np.unique(domain) if g != "?"}
        for label, mask in groups.items():
            print(name, "|", label, scoreboard({name: d}, mask=mask).select(
                "n", "log_MAE", "growth_R2", "MAE", "direction", "cover80").row(0, named=True), flush=True)
    pl.concat([d.with_columns(model=pl.lit(k)) for k, d in results.items()]).write_parquet(OUT / "tune_data.parquet")


def compare_encoders():
    """Which text model best links topics that go on to grow together? Scored on the tuning origins."""
    rows = []
    for name in TEXT_MODELS:
        panel = load_panel(text_model=name)
        active = {y: eligible(panel, y) for y in range(1985, LAST + 1)}
        train = ~holdout_mask(panel)
        row = {"encoder": name.split("/")[-1]}
        # Does the neighbours' past growth say something about a topic's future beyond its own past growth?
        near, gain = panel.series["neighbour"], []
        for o in TUNE_ORIGINS:
            i, t = active[o], panel.col(o)
            own, others = (a[i, t] - a[i, t - 5] for a in (panel.y, near))
            future = panel.y[i, t + 5] - panel.y[i, t]
            rest = [v - np.polyval(np.polyfit(own, v, 1), own) for v in (others, future)]
            gain.append(np.corrcoef(*rest)[0, 1])
        row["neighbour_signal"] = np.mean(gain)
        for label, sources in (("log_MAE_text", ("grant", "parentgrant", "neighbour", "text")), ("log_MAE_v2", V2)):
            d = backtest(panel, M.boosting, TUNE_ORIGINS, until=TUNE_UNTIL, sources=sources, centre=True, active=active,
                         train_idx=train, horizons=[5], cache={})
            row[label] = scoreboard({name: d})["log_MAE"][0]
        rows.append(row)
        print(row, flush=True)
    pl.DataFrame(rows).write_csv(OUT / "encoder_scores.csv", float_precision=4)


def run(stage):
    OUT.mkdir(exist_ok=True)
    panel = load_panel()
    new_topic = holdout_mask(panel)
    active = {y: eligible(panel, y) for y in range(1985, LAST + 1)}
    print(f"{len(panel.items):,} series; active at origins: {[int(active[o].sum()) for o in TUNE_ORIGINS]}", flush=True)
    results = {}
    for name, model, kwargs in configs(stage, panel, active, ~new_topic):
        start = time.time()
        results[name] = backtest(panel, model, TUNE_ORIGINS, until=TUNE_UNTIL, **kwargs)
        m = scoreboard({name: results[name]}).row(0, named=True)
        print(f"{name:38s} {time.time() - start:5.0f}s  log_MAE {m['log_MAE']:.4f}  growth_R2 {m['growth_R2']:.3f}  "
              f"MAE {m['MAE']:.3f}  direction {m['direction']:.3f}  R2 {m['R2']:.4f}", flush=True)
    pl.concat([d.with_columns(model=pl.lit(k)) for k, d in results.items()], how="diagonal").write_parquet(
        OUT / f"tune_{stage}.parquet"
    )
    paper = panel.items["paper"].to_numpy()
    pl.Config.set_tbl_rows(40), pl.Config.set_tbl_cols(12), pl.Config.set_tbl_formatting("ASCII_FULL_CONDENSED")
    groups = {"all topics": np.ones(len(paper), bool), "the paper's topics": paper, "unseen topics": new_topic}
    for label, mask in groups.items():
        print(f"\n5 years ahead, {label}\n{scoreboard(results, mask=mask)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "encoders":
        compare_encoders()
    elif sys.argv[1] == "data":
        compare_data(sys.argv[2])
    else:
        run(sys.argv[1])
