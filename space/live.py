"""Yearly counts from the live OpenAlex API, for topics that are not in the prepared list.

    python space/live.py    # rebuild calibration.json (needs the repository's data folder; about 45 requests)

The live database keeps growing, so its counts run higher or lower than the snapshot the model learned from. The yearly
ratio between the two, measured on 42 reference terms, is stored in calibration.json and divided out.
"""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests

FILE = Path(__file__).parent / "calibration.json"
FIRST, LAST = 1980, 2024  # 2025 is still being filled in the live database
TYPES = ["article", "review", "preprint", "letter", "book-chapter", "dissertation", "book", "conference-paper",
         "conference-abstract", "editorial"]


class Unavailable(Exception):
    pass


def words(text):
    """Lower-case words separated by single spaces, the form in which titles are matched."""
    return " ".join(re.findall(r"[^\W_]+", text.lower()))


@lru_cache(maxsize=2000)
def raw_counts(term):
    """English papers per year whose title contains the phrase, in singular or plural."""
    query = {
        "filter": f'title.search:"{words(term)}",type:{"|".join(TYPES)},language:en,publication_year:{FIRST}-{LAST}',
        "group_by": "publication_year",
    }
    if key := os.environ.get("OPENALEX_API_KEY"):
        query["api_key"] = key
    try:
        reply = requests.get("https://api.openalex.org/works", params=query, timeout=30)
        reply.raise_for_status()
        found = {int(g["key"]): g["count"] for g in reply.json()["group_by"]}
    except (requests.RequestException, ValueError, KeyError) as error:
        raise Unavailable from error
    return np.array([found.get(y, 0) for y in range(FIRST, LAST + 1)], dtype=float)


def counts(term):
    """Papers per year on the scale of the snapshot, with that snapshot's yearly totals."""
    saved = json.loads(FILE.read_text(encoding="utf8"))
    return raw_counts(term) / np.array(saved["ratio"]), np.array(saved["totals"], dtype=float)


def calibrate(terms=42):
    import polars as pl

    data = FILE.parents[1] / "data"
    years = list(range(FIRST, LAST + 1))
    totals = pl.read_parquet(data / "totals.parquet").filter(pl.col("year").is_in(years)).sort("year")
    papers = pl.read_parquet(data / "counts.parquet").filter(pl.col("kind") == "term", pl.col("year").is_in(years))
    wide = papers.group_by("key").agg(pl.col("papers").filter(pl.col("year") == y).sum().alias(str(y)) for y in years)
    field = pl.read_parquet(data / "topics.parquet").select(main_topic=pl.col("key").cast(pl.Int64), field="field")
    main = pl.read_parquet(data / "terms.parquet").select("key", pl.col("main_topic").cast(pl.Int64))
    wide = (
        wide.filter(pl.col("1985") >= 40, pl.col("2024").is_between(500, 15000))
        .filter(pl.col("key").str.contains("^[A-Za-z ]+$"))
        .join(main, on="key").join(field, on="main_topic", how="left").sort("key")
        .sample(fraction=1, shuffle=True, seed=1).group_by("field", maintain_order=True).head(2).head(terms)
    )
    ours = wide.select(str(y) for y in years).to_numpy()
    theirs = np.array([raw_counts(k) for k in wide["key"]])
    ratio = np.exp(np.median(np.log((theirs + 0.5) / (ours + 0.5)), axis=0))
    saved = {"ratio": ratio.round(4).tolist(), "totals": totals["papers"].to_list()}
    FILE.write_text(json.dumps(saved), encoding="utf8")


if __name__ == "__main__":
    calibrate()
