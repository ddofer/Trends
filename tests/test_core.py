"""Checks that forecasts cannot see the future and land on the right years. Uses a small synthetic panel."""
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
import build_data
import evaluate
import features
import models
import net

ORIGIN = 2010


def make_panel(n=300, seed=0):
    rng = np.random.default_rng(seed)
    years = np.arange(1980, 2025)
    papers = rng.poisson(np.exp(4 + np.cumsum(rng.normal(0.02, 0.1, (n, len(years))), axis=1))).astype(float)
    total = np.full(len(years), 1e6)
    y = features.log_share(papers, total)
    series = {k: y + rng.normal(0, 0.2, y.shape) for k in ("review", "grant", "patent", "parent_field", "neighbour")}
    items = pl.DataFrame({"name": [f"topic {i}" for i in range(n)]})
    return features.Panel(items, years, papers, y, series, rng.normal(size=(n, 4)))


def change_future(panel):
    """Same past, very different years after the origin."""
    t = panel.col(ORIGIN) + 1
    new = make_panel()
    for a in (new.papers, new.y, *new.series.values()):
        a[:, t:] = a[:, t:] * 3 + 7
    return new


@pytest.fixture(scope="module")
def panels():
    p = make_panel()
    return p, change_future(p)


def test_features_and_eligibility_ignore_the_future(panels):
    a, b = panels
    assert features.make_features(a, ORIGIN).equals(features.make_features(b, ORIGIN), null_equal=True)
    assert (features.eligible(a, ORIGIN) == features.eligible(b, ORIGIN)).all()


def test_changing_the_past_does_change_features(panels):
    """Guards the test above against passing because nothing is read at all."""
    a, _ = panels
    b = make_panel()
    b.y[:, b.col(ORIGIN) - 2] += 1
    assert not features.make_features(a, ORIGIN).equals(features.make_features(b, ORIGIN))


def test_chronos_inputs_ignore_the_future(panels):
    a, b = (models.chronos_inputs(p, range(50), p.col(ORIGIN), ("grant", "parent")) for p in panels)
    for x, z in zip(a, b):
        np.testing.assert_array_equal(x["target"], z["target"])
        assert x["past_covariates"].keys() == {"grant", "parent_field"}
        for k in x["past_covariates"]:
            np.testing.assert_array_equal(x["past_covariates"][k], z["past_covariates"][k])


@pytest.mark.parametrize("extra", [{"transform": "minus_field"}, {"centre": True, "decay": 0.9},
                                   {"centre": True, "bags": 2, "column_share": 0.5}, {"learner": "ridge"}])
def test_boosting_trains_and_predicts_without_the_future(panels, extra):
    out = []
    for p in panels:
        active = {y: features.eligible(p, y) for y in range(1990, ORIGIN + 1)}
        out.append(models.boosting(p, ORIGIN, np.arange(300), active=active, train_idx=np.ones(300, bool),
                                   first_origin=1995, iterations=20, horizons=[1, 5], **extra))
    np.testing.assert_allclose(out[0], out[1], rtol=1e-4)


def test_horizon_h_is_scored_against_year_origin_plus_h(panels):
    p, _ = panels
    def perfect(panel, origin, idx):
        t = panel.col(origin)
        return panel.y[idx, t + 1 : t + 1 + features.HORIZON][..., None]
    d = evaluate.backtest(p, perfect, [ORIGIN])
    assert evaluate.metrics(d)["log_MAE"] == 0
    assert d["h"].unique().sort().to_list() == list(range(1, features.HORIZON + 1))


def test_term_matching_uses_whole_words():
    patterns = pl.DataFrame({"term": ["RNA", "stem cells"], "pattern": [" rna ", " stem cell "]})
    hits = build_data.matched_terms(pl.Series(["RNA-binding in stem cell lines", "External journal", None]), patterns)
    assert sorted(hits.rows()) == [(0, "RNA"), (0, "stem cells")]


def test_patent_numbers_fall_in_increasing_years():
    numbers = list(build_data.FIRST_PATENT.values())
    assert numbers == sorted(numbers) and build_data.FIRST_PATENT[2020] == 10524402


def test_missing_latest_year_is_carried_forward():
    share = features.carry_forward(np.array([[1.0, 2.0, 9.0]]), np.array([5, 5, 0]))
    assert share.tolist() == [[1.0, 2.0, 2.0]]


def test_early_origins_leave_long_features_blank(panels):
    f = features.make_features(panels[0], 1985)
    assert f["own_slope10"].is_nan().all() and f["own_slope5"].is_finite().all()


@pytest.mark.skipif(not (features.DATA / "counts.parquet").exists(), reason="data not built")
def test_real_counts_stay_within_yearly_totals():
    totals = pl.read_parquet(features.DATA / "totals.parquet").select("year", total="papers")
    counts = pl.read_parquet(features.DATA / "counts.parquet").join(totals, on="year")
    assert counts.filter(pl.col("papers") > pl.col("total")).is_empty()
    assert counts.filter((pl.col("reviews") > pl.col("papers")) | (pl.col("pubmed") > pl.col("papers"))).is_empty()


@pytest.mark.skipif(not (features.DATA / "forecasts.parquet").exists(), reason="forecast not built")
def test_published_forecasts_cover_the_next_years():
    f = pl.read_parquet(features.DATA / "forecasts.parquet")
    assert f["year"].unique().sort().to_list() == list(range(features.LAST + 1, features.LAST + 1 + features.HORIZON))
    assert f.filter(~pl.col("share").is_between("low", "high")).is_empty()


def write_papers(folder, titles, year=2023, **columns):
    """One raw papers file and its details file, in the layout `fetch` produces."""
    n = len(titles)
    d = {"id": list(range(n)), "title": titles, "year": [year] * n, "type": ["article"] * n, "lang": ["en"] * n,
         "topic": [1] * n, "pubmed": [False] * n} | columns
    path = folder / "works/part_0.parquet"
    path.parent.mkdir(parents=True)
    (folder / "works_details").mkdir()
    d = pl.DataFrame(d).with_columns(pl.col("year").cast(pl.Int16), pl.col("topic").cast(pl.Int32))
    d.write_parquet(path)
    d.select("year", "type", authors=3, countries=2, institutions=1, references=10).write_parquet(
        folder / "works_details/part_0.parquet")
    return path


PATTERNS = pl.DataFrame({"term": ["p53", "mice"], "pattern": [" p53 ", " mice "], "paper": [False, False]})
NO_PATENTS = pl.DataFrame(schema={"id": pl.Int64, "patent_year": pl.Int64, "patents": pl.UInt32})


def test_records_that_are_not_papers_are_dropped(tmp_path, monkeypatch):
    junk = ["quiff, n.³", "Data from Loss of p53 in mice", "Supplementary Figure Legend from Loss of p53 in mice",
            "Figure 1 from Loss of p53 in mice", *[f"Data for Project {i} from May 2023" for i in range(3)]]
    papers = ["Loss of p53 in mice", "Supplementary motor area in speech", "Data-driven control from noisy signals",
              "Supplemental oxygen in COPD", "Figure skating injuries"]
    path = write_papers(tmp_path, junk + papers)
    monkeypatch.setattr(build_data, "REPEATS", 3)
    w = build_data.read_papers(path, build_data.repeated_titles([path]))
    series, totals, _, _ = build_data.count_works(w, PATTERNS, NO_PATENTS)
    assert totals["papers"].to_list() == [len(papers)]
    assert series.filter(pl.col("key") == "p53")["papers"].to_list() == [1]


def test_details_must_line_up_with_papers(tmp_path):
    path = write_papers(tmp_path, ["p53 in mice", "p53 in rats"])
    d = tmp_path / "works_details/part_0.parquet"
    pl.read_parquet(d).with_columns(year=pl.Series([2023, 2001], dtype=pl.Int16)).write_parquet(d)
    with pytest.raises(ValueError, match="line up"):
        build_data.read_papers(path, build_data.repeated_titles([path]))


def test_citations_count_in_the_year_they_are_made(tmp_path, monkeypatch):
    papers, pairs = tmp_path / "papers.parquet", tmp_path / "pairs.parquet"
    ids = pl.DataFrame({"id": [1, 2, 3, 4], "year": [2000, 2001, 2010, 1990], "topic": [7, 7, 8, 8]}).with_columns(
        pl.col("year").cast(pl.Int16), pl.col("topic").cast(pl.Int32))
    ids.write_parquet(papers)
    pl.DataFrame({"id": [1], "term": ["p53"]}).write_parquet(pairs)
    raw = tmp_path / "openalex/works_referenced_works"
    raw.mkdir(parents=True)
    # 2 and 3 cite 1; 4 is older than the paper it "cites", so that link is an error in the data
    pl.DataFrame({"citing": [2, 3, 4], "cited": [1, 1, 1]}).write_parquet(raw / "part_0.parquet")
    monkeypatch.setattr(build_data, "RAW", tmp_path)
    counts, totals = build_data.count_citations([papers], [pairs])
    got = counts.filter(pl.col("key") == "p53").sort("year").select("year", "cites", "freshcites").rows()
    assert got == [(2001, 1, 1), (2010, 1, 0)]
    assert totals["cites"].sum() == 2


def test_partner_growth_ignores_later_years(tmp_path):
    years = range(2000, 2011)
    rows = [("term", k, y, 50 + 5 * (y - 2000) * (k == "a")) for k in ("a", "b", "c") for y in years]
    counts = pl.DataFrame(rows, schema=["kind", "key", "year", "papers"], orient="row").with_columns(
        pl.col("year").cast(pl.Int16))
    totals = pl.DataFrame({"year": list(years), "papers": [1000] * 11}).with_columns(pl.col("year").cast(pl.Int16))
    pairs = tmp_path / "pairs.parquet"
    pl.DataFrame({"id": [1, 1, 2, 2], "term": ["a", "b", "b", "c"], "year": [2006] * 4, "topic": [1] * 4}).with_columns(
        pl.col("year").cast(pl.Int16), pl.col("topic").cast(pl.Int32)).write_parquet(pairs)
    now = build_data.partner_growth(counts, totals, [pairs]).sort("kind", "key")
    later = counts.with_columns(pl.when(pl.col("year") > 2006).then(9999).otherwise("papers").alias("papers"))
    assert now.equals(build_data.partner_growth(later, totals, [pairs]).sort("kind", "key"))
    mean = {k: p / n for k, p, n in now.filter(pl.col("kind") == "term").select("key", "partner", "partnered").rows()}
    assert mean["b"] > 0 and mean["a"] == pytest.approx(0)  # b keeps company with rising a; a only with flat b


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_network_trains_and_predicts_without_the_future(panels):
    panel, changed = panels
    active = {y: np.ones(len(panel.items), bool) for y in range(1980, 2025)}
    idx = np.arange(40)
    a, b = (
        net.network(p, ORIGIN, idx, active, np.ones(len(p.items), bool), sources=("grant", "text"), epochs=1,
                    batch=512)
        for p in (panel, changed)
    )
    assert a.shape == (40, features.HORIZON, 3)
    assert (np.diff(a, axis=2) >= 0).all()  # low, middle, high in order
    assert np.allclose(a, b, atol=0.02)  # GPU arithmetic is not exactly repeatable


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_saved_network_forecasts_the_same_on_a_cpu(panels, tmp_path):
    panel, _ = panels
    everyone = {y: np.ones(len(panel.items), bool) for y in range(1980, 2025)}
    model = net.train(panel, ORIGIN, everyone, everyone[ORIGIN], epochs=1, batch=512, members=4)
    model.save(tmp_path)
    x, last = features.make_features(panel, ORIGIN), panel.y[:, panel.col(ORIGIN)]
    assert np.allclose(model.predict(x, last), net.Forecaster.load(tmp_path).predict(x, last), atol=0.02)


def test_grant_money_is_in_dollars_and_capped(tmp_path, monkeypatch):
    n = 200
    folder = tmp_path / "openalex/awards"
    folder.mkdir(parents=True)
    pl.DataFrame({
        "year": [2010] * n, "title": ["p53 in mice"] + ["other work"] * (n - 2) + ["p53 centre"],
        "description": [None] * n, "provenance": ["nih_exporter"] * (n - 1) + ["cordis"],
        "amount": [200_000.0] * (n - 1) + [1e10], "currency": ["USD"] * (n - 1) + ["EUR"],
    }, schema_overrides={"description": pl.String}).write_parquet(folder / "a.parquet")
    monkeypatch.setattr(build_data, "RAW", tmp_path)
    terms, totals = build_data.count_grants(PATTERNS)
    p53 = terms.filter(pl.col("key") == "p53").sum()
    assert (p53["grants"][0], p53["allgrants"][0]) == (1, 2)
    assert p53["money"][0] == pytest.approx(2)  # $200,000 in units of $100,000
    assert p53["allmoney"][0] == pytest.approx(4)  # the huge grant is capped at that year's 99th percentile
    assert totals.sum()["grants"][0] == n - 1
