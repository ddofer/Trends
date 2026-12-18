"""Turn yearly counts into a dense topic-by-year panel and leak-free features for any forecast origin.

Every feature at origin year T uses only columns up to T, so slicing the panel at T is the whole safeguard.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path(os.environ.get("SCITRENDS_DATA", Path(__file__).parent / "data"))
FIRST, LAST = 1980, 2025
HORIZON = 10  # years ahead
LEVELS = ["topic", "subfield", "field", "domain"]
TEXT_MODEL = "BAAI/bge-small-en-v1.5"
TEXT_DIMS, TEXT_MORE = 24, 64  # `textmore` adds the rest
# Companion series that are averages or ratios; the others are shares that compare directly with popularity.
RATIOS = ["review", "pubmed", "team", "abroad", "reading", "preprint", "impact", "partner", "spread",
          "money_size"]


@dataclass
class Panel:
    items: pl.DataFrame  # one row per series: kind, key, name, paper, topic, subfield, field, domain
    years: np.ndarray
    papers: np.ndarray  # raw counts, item x year
    y: np.ndarray  # log share of that year's papers, per 100,000
    series: dict = field(default_factory=dict)  # companion series, each item x year
    text: np.ndarray | None = None  # reduced name embeddings

    def col(self, year):
        return int(year - self.years[0])


def log_share(counts, totals):
    return np.log((counts + 0.5) / np.maximum(totals, 1) * 1e5)


def to_dense(df, keys, column, years):
    """Long (key, year, value) counts to an item x year array; missing years are true zeros."""
    out = np.zeros((len(keys), len(years)))
    index = pl.DataFrame({"key": keys}).with_row_index("i")
    d = df.join(index, on="key").filter(pl.col("year").is_between(years[0], years[-1]))
    out[d["i"].to_numpy(), d["year"].to_numpy().astype(int) - years[0]] = d[column].to_numpy()
    return out


def carry_forward(share, totals, floor=0.25):
    """Repeat the last covered year where a source is missing or barely started, instead of showing noise or a fall.

    Patents stop at 2023, and the newest grants are still being added.
    """
    for t in range(1, len(totals)):
        if totals[t] <= floor * totals[:t].max():
            share[:, t] = share[:, t - 1]
    return share


def average(total, papers, all_total, all_papers, prior=20):
    """Mean per paper, pulled towards that year's overall mean when a topic has few papers."""
    typical = all_total / np.maximum(all_papers, 1)
    return (total + prior * typical) / (papers + prior)


def group_sum(values, groups):
    """Sum rows by group label and hand each item its group's total."""
    labels, index = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    total = np.zeros((len(labels), values.shape[1]))
    np.add.at(total, index, values)
    return labels, total


def load_panel(min_papers=30, embeddings=True, text_model=TEXT_MODEL):
    counts = pl.read_parquet(DATA / "counts.parquet")
    totals = pl.read_parquet(DATA / "totals.parquet")
    topics = pl.read_parquet(DATA / "topics.parquet").with_columns(pl.col("key").cast(pl.Int32))
    terms = pl.read_parquet(DATA / "terms.parquet")
    years = np.arange(FIRST, LAST + 1)

    meta_terms = terms.select(kind=pl.lit("term"), key="key", name="key", paper="paper", topic_id="main_topic")
    meta_topics = topics.select(
        kind=pl.lit("topic"), key=pl.col("key").cast(pl.String), name="name", paper=pl.lit(False), topic_id="key"
    )
    tree = topics.select(topic_id="key", topic="name", subfield="subfield", field="field", domain="domain")
    items = pl.concat([meta_terms, meta_topics]).join(tree, on="topic_id", how="left", maintain_order="left")

    dense = {}
    for c in ("papers", "pubmed", "reviews", "preprints", "international", "authors", "references", "grants",
              "allgrants", "money", "allmoney", "patents", "cites", "freshcites", "partner", "partnered", "spread"):
        parts = []
        for kind in ("term", "topic"):
            keys = items.filter(pl.col("kind") == kind)["key"].to_list()
            parts.append(to_dense(counts.filter(pl.col("kind") == kind), keys, c, years))
        dense[c] = np.vstack(parts)
    totals = totals.with_columns(key=pl.lit("all"))
    total = {c: to_dense(totals, ["all"], c, years)[0] for c in totals.columns if c not in ("key", "year")}

    # Grants carry no topic label, so a topic's grants are those of the terms that belong to it.
    is_topic = (items["kind"] == "topic").to_numpy()
    ids = items["topic_id"].to_numpy()
    for c in ("grants", "allgrants", "money", "allmoney"):
        labels, summed = group_sum(dense[c][~is_topic], ids[~is_topic])
        where = {k: i for i, k in enumerate(labels)}
        for i in np.flatnonzero(is_topic):
            if str(ids[i]) in where:
                dense[c][i] = summed[where[str(ids[i])]]

    series = {
        "review": np.log((dense["reviews"] + 0.5) / (dense["papers"] + 1)),
        "pubmed": (dense["pubmed"] + 0.5) / (dense["papers"] + 1),
        "grant": carry_forward(log_share(dense["grants"], total["grants"]), total["grants"]),
        "allgrant": carry_forward(log_share(dense["allgrants"], total["allgrants"]), total["allgrants"]),
        "money_core": carry_forward(log_share(dense["money"], total["money"]), total["grants"]),
        "money_all": carry_forward(log_share(dense["allmoney"], total["allmoney"]), total["allgrants"]),
        "money_size": np.log(
            average(dense["allmoney"], dense["allgrants"], total["allmoney"], total["allgrants"]) + 0.01),
        "patent": carry_forward(log_share(dense["patents"], total["patents"]), total["patents"]),
        "cite": log_share(dense["cites"], total["cites"]),
        "fresh": log_share(dense["freshcites"], total["freshcites"]),
        "partner": dense["partner"] / (dense["partnered"] + 20),
        "spread": dense["spread"],
    }
    for name, c in (("team", "authors"), ("reading", "references"), ("abroad", "international"),
                    ("preprint", "preprints")):
        series[name] = np.log(average(dense[c], dense["papers"], total[c], total["papers"]) + 1e-3)
    # Citations to papers of the last three years, per such paper.
    young = sum(np.pad(dense["papers"], ((0, 0), (k, 0)))[:, : len(years)] for k in range(3))
    series["impact"] = np.log((dense["freshcites"] + 0.5) / (young + 5))
    # Parents: popularity and funding of the topic, subfield, field and domain each series sits in.
    topic_rows = {c: dense[c][is_topic] for c in ("papers", "grants")}
    for level in LEVELS:
        groups = items[level].fill_null("?").to_numpy()
        for c, name in (("papers", f"parent_{level}"), ("grants", f"parentgrant_{level}")):
            labels, summed = group_sum(topic_rows[c], groups[is_topic])
            lookup = {k: i for i, k in enumerate(labels)}
            index = np.array([lookup.get(g, -1) for g in groups])
            values = np.where(index[:, None] >= 0, summed[index], 0)
            series[name] = carry_forward(log_share(values, total[c]), total[c])

    keep = dense["papers"].max(axis=1) >= min_papers
    panel = Panel(
        items=items.filter(pl.Series(keep)),
        years=years,
        papers=dense["papers"][keep],
        y=log_share(dense["papers"][keep], total["papers"]),
        series={k: v[keep] for k, v in series.items()},
    )
    if embeddings:
        add_text(panel, text_model)
    return panel


def embed(names, model=TEXT_MODEL):
    """Unit-length text embeddings, kept on disk so each name is only encoded once per model."""
    import torch
    from sentence_transformers import SentenceTransformer

    cache = DATA / f"text_{model.split('/')[-1]}.npz"
    known, vectors = [], None
    if cache.exists():
        saved = np.load(cache, allow_pickle=False)
        known, vectors = saved["names"].tolist(), saved["e"]
    have = set(known)
    missing = [n for n in dict.fromkeys(names) if n not in have]
    if missing:
        half = {"model_kwargs": {"dtype": torch.bfloat16}} if torch.cuda.is_available() else {}
        new = SentenceTransformer(model, **half).encode(
            missing, batch_size=256, normalize_embeddings=True, convert_to_tensor=True).float().cpu().numpy()
        known, vectors = known + missing, new if vectors is None else np.vstack([vectors, new])
        np.savez(cache, names=np.array(known), e=vectors)
    row = {n: i for i, n in enumerate(known)}
    return vectors[[row[n] for n in names]]


def text_names(items):
    return [f"{n} ({f})" for n, f in zip(items["name"], items["subfield"].fill_null("science"))]


def add_text(panel, model=TEXT_MODEL, dims=TEXT_MORE, neighbours=15):
    """Embed topic names; add the combined popularity of each topic's nearest neighbours in meaning."""
    import torch

    e = embed(text_names(panel.items), model)
    centred = e - e.mean(0)
    _, _, axes = np.linalg.svd(centred[np.random.default_rng(0).permutation(len(e))[:20000]], full_matrices=False)
    panel.text = centred @ axes[:dims].T
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.tensor(e, device=device, dtype=torch.float32)
    near = np.empty((len(e), neighbours), dtype=int)
    for s in range(0, len(t), 4096):
        score = t[s : s + 4096] @ t.T
        score[torch.arange(len(score)), torch.arange(s, s + len(score))] = -1  # not its own neighbour
        near[s : s + 4096] = score.topk(neighbours).indices.cpu().numpy()
    # Sum papers rather than averaging logs: a neighbour that does not exist yet must not hint that it will.
    total = np.exp(np.median(np.log(panel.papers + 0.5) - panel.y, axis=0)) * 1e5
    panel.series["neighbour"] = log_share(sum(panel.papers[near[:, j]] for j in range(neighbours)), total)


def eligible(panel, year, mean_papers=10):
    """Topics active at the origin, judged only on the five years up to it."""
    recent = panel.papers[:, panel.col(year) - 4 : panel.col(year) + 1]
    return (recent.mean(1) >= mean_papers) & ((recent > 0).sum(1) >= 4)


def lagged_change(a, t, k):
    return a[:, t] - a[:, t - k] if t - k >= 0 else np.full(len(a), np.nan)


def make_features(panel, year):
    """Features at one origin. Name prefixes mark the group, so ablations can drop a whole source."""
    t = panel.col(year)
    y = panel.y[:, : t + 1]
    f = {f"own_change{k}": lagged_change(y, t, k) for k in (1, 2, 3, 4, 5, 7, 10, 15)}
    step = np.diff(y[:, -11:], axis=1)
    f["own_volatility"] = step.std(1)
    f["own_accel"] = step[:, -3:].mean(1) - step[:, :-3].mean(1)
    for w in (5, 10):
        x = np.arange(w) - (w - 1) / 2
        f[f"own_slope{w}"] = (y[:, -w:] @ x) / (x @ x) if y.shape[1] >= w else np.full(len(y), np.nan)
    f["own_below_peak"] = y[:, -1] - y.max(1)
    f["own_above_low"] = y[:, -1] - y.min(1)
    f["own_level"] = y[:, -1]
    f["own_log_papers"] = np.log1p(panel.papers[:, t])
    seen = panel.papers[:, : t + 1] >= 3
    f["own_age"] = np.where(seen.any(1), t - seen.argmax(1), 0).astype(float)
    for name, s in panel.series.items():
        s = s[:, : t + 1]
        for k in (1, 3, 5, 10):
            f[f"{name}_change{k}"] = lagged_change(s, t, k)
        f[f"{name}_gap"] = s[:, -1] if name in RATIOS else s[:, -1] - y[:, -1]
    if panel.text is not None:
        f |= {f"{'text' if i < TEXT_DIMS else 'textmore'}_{i}": panel.text[:, i] for i in range(panel.text.shape[1])}
    return pl.DataFrame(f).cast(pl.Float32)
