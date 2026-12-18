"""SciTrends demo: past and forecast popularity of research topics."""
import re
from functools import lru_cache
from pathlib import Path

import gradio as gr
import live
import numpy as np
import plotly.graph_objects as go
import polars as pl
import spaces
import torch

from features import Panel, eligible, log_share, make_features
from net import Forecaster

HERE = Path(__file__).parent
DATA = HERE / "data"
COLOURS = ["#0072B2", "#D55E00", "#009E73", "#AA4499", "#8C6D00", "#4B4B4B"]  # distinct for colour-blind readers
MOST = len(COLOURS)
EXAMPLES = ["CRISPR, Gene therapy, Monoclonal antibodies", "Deep learning, Expert system, Fuzzy logic",
            "Perovskite solar cell, Wind power, Nuclear power"]

forecasts = pl.read_parquet(DATA / "forecasts.parquet")
history = pl.read_parquet(DATA / "history.parquet")
LAST, END = forecasts["year"].min() - 1, forecasts["year"].max()
FIELDS = sorted(forecasts["field"].drop_nulls().unique().to_list())
model = Forecaster.load(HERE / "models/any_topic", "cuda" if torch.cuda.is_available() else "cpu")


def single(name):
    """A lookup key that treats singular and plural alike."""
    return re.sub(r"(?<=[^s\W])s$", "", live.words(name))


index = {}
for row, (name, _) in enumerate(history.select("name", "kind").rows()):  # terms come first, then OpenAlex categories
    index.setdefault(single(name), row)
latest = np.array([h[-1] for h in history["share"].to_list()])


def listed(row):
    r = history.row(row, named=True)
    f = forecasts.filter(pl.col("kind") == r["kind"], pl.col("key") == r["key"]).sort("year")
    years = np.arange(LAST - len(r["share"]) + 1, LAST + 1)
    return {"name": r["name"], "years": years, "past": np.array(r["share"]), "start": LAST,
            "future": f.select("low", "share", "high").to_numpy()}


@spaces.GPU(duration=10)
def predict(features, last):
    """Runs in a separate GPU process on ZeroGPU hardware, where Polars would hang, so it takes plain arrays."""
    return model.predict(features, last)


@lru_cache(maxsize=5000)
def looked_up(name):
    """Count a topic that is not in the list in OpenAlex, and forecast it from its own history. Kept for repeat use."""
    papers, totals = live.counts(name)
    if papers[-5:].sum() < 5:
        return None
    papers = papers[None]
    years = np.arange(live.FIRST, live.LAST + 1)
    panel = Panel(None, years, papers, log_share(papers, totals))
    found = {"name": name, "years": years, "past": 1e5 * papers[0] / totals, "start": live.LAST, "future": None}
    if eligible(panel, live.LAST)[0]:
        features = make_features(panel, live.LAST).select(model.columns).to_numpy()
        found["future"] = np.exp(predict(features, panel.y[:, -1])[0])
    return found


def similar(name, count=4):
    """Popular listed topics that share a word with a name that was not found."""
    wanted = {w for w in single(name).split() if len(w) > 3}
    hits = [(len(wanted & set(k.split())), latest[i], i) for k, i in index.items() if wanted & set(k.split())]
    return [history["name"][i] for *_, i in sorted(hits, reverse=True)[:count]]


def draw(topics, log_scale, narrow=False):
    """Lines named at their ends, or in a legend on a narrow screen."""
    fig = go.Figure()
    for t, colour in zip(topics, COLOURS):
        band = f"rgba({int(colour[1:3], 16)},{int(colour[3:5], 16)},{int(colour[5:], 16)},0.14)"
        end_x, end_y = t["years"][-1], t["past"][-1]
        shown = np.where(t["past"] > 0, t["past"], np.nan) if log_scale else t["past"]
        fig.add_scatter(x=t["years"], y=shown, mode="lines", line=dict(color=colour, width=2.5), name=t["name"],
                        showlegend=True, hovertemplate="%{x}: %{y:.3g}")
        if t["future"] is not None:
            x = np.arange(t["start"], t["start"] + len(t["future"]) + 1)
            low, mid, high = np.vstack([[t["past"][-1]] * 3, t["future"]]).T
            fig.add_scatter(x=np.r_[x, x[::-1]], y=np.r_[high, low[::-1]], fill="toself", fillcolor=band,
                            line=dict(width=0), hoverinfo="skip", showlegend=False)
            fig.add_scatter(x=x, y=mid, mode="lines", line=dict(color=colour, width=2.5, dash="dot"),
                            name=t["name"], customdata=np.stack([low, high], 1), showlegend=False,
                            hovertemplate="%{x} forecast: %{y:.3g} (%{customdata[0]:.3g} to %{customdata[1]:.3g})")
            end_x, end_y = x[-1], mid[-1]
        t["end"] = (end_x, end_y)
    top = max((max(np.nanmax(t["past"]), t["end"][1]) for t in topics), default=1)
    # Names at the line ends, nudged apart when two lines finish close together.
    last_y, gap = None, 0.06
    for i in [] if narrow else sorted(range(len(topics)), key=lambda i: topics[i]["end"][1]):
        x, y = topics[i]["end"]
        at = np.log10(max(y, 1e-4)) / 4 if log_scale else y / top
        place = at if last_y is None else max(at, last_y + gap)
        last_y = place
        fig.add_annotation(x=x, y=np.log10(max(y, 1e-4)) if log_scale else y, text=topics[i]["name"], showarrow=False,
                           xanchor="left", xshift=8, yshift=(place - at) * 400, font=dict(color=COLOURS[i], size=14))
    fig.add_vline(x=LAST + 0.5, line=dict(color="#999999", width=1, dash="dot"))
    fig.add_annotation(x=LAST + 0.5, y=1, yref="paper", text="forecast", showarrow=False, xanchor="left",
                       xshift=3 if narrow else 6, font=dict(color="#666666", size=10 if narrow else 13))
    title = dict(text="Papers per 100,000 published that year", font=dict(size=12 if narrow else 15), x=0, xref="paper")
    fig.update_layout(
        template="plotly_white", height=500, showlegend=narrow, hovermode="closest", title=title,
        margin=dict(l=10, r=10 if narrow else 190, t=36, b=10), legend=dict(orientation="h", y=-0.1),
        font=dict(size=14, color="#222222"),
    )
    fig.update_xaxes(range=[1980, END], showgrid=False, ticks="outside")
    fig.update_yaxes(type="log" if log_scale else "linear", dtick=1 if log_scale else None, rangemode="tozero",
                     gridcolor="#E8E8E8", zeroline=False)
    return fig


def number(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:.3g}"


def compare(text, log_scale, request: gr.Request = None):
    asked = [n.strip() for n in re.split(r"[,;\n]", text or "") if live.words(n)]
    names = list({single(n): n for n in reversed(asked)}.values())[::-1]  # each topic once
    if not names:
        raise gr.Error("Type at least one topic, for example: CRISPR")
    topics, notes, counted_now = [], [], []
    if len(names) > MOST:
        notes.append(f"Showing the first {MOST} topics.")
    for name in names[:MOST]:
        row = index.get(single(name))
        if row is None and len(live.words(name)) < 3:
            notes.append(f"**{name}** is too short to look up.")
            continue
        try:
            found = listed(row) if row is not None else looked_up(live.words(name))
        except live.Unavailable:
            notes.append(f"**{name}** is not in the prepared list, and OpenAlex could not be reached to count it. "
                         "Try again later.")
            found = None
        else:
            if found is None:
                notes.append(f"**{name}**: almost no English papers have this in their title.")
            elif row is None and found["future"] is None:
                notes.append(f"**{name}** has too few papers to forecast (under 10 a year), so only its past is shown.")
            elif row is None:
                counted_now.append(f"**{name}**")
        if found is None and (others := similar(name)):
            notes.append("Similar topics in the list: " + ", ".join(others) + ".")
        if found is not None:
            topics.append(found if row is not None else found | {"name": name})
    if counted_now:
        notes.append(f"Not in the prepared list: {', '.join(counted_now)}. Counted in OpenAlex just now and "
                     f"forecast from past popularity alone, up to {live.LAST}, so less certain.")
    rows = []
    for t in topics:
        row = {"Topic": t["name"], "Last counted year": f"{t['start']}: {number(t['past'][-1])}"}
        for year in (LAST + 5, END):
            at = year - t["start"] - 1
            known = t["future"] is not None and at < len(t["future"])
            low, mid, high = t["future"][at] if known else (np.nan,) * 3
            row[f"{year} forecast"] = number(mid) if known else "–"
            row[f"{year} likely range"] = f"{number(low)} to {number(high)}" if known else "–"
            row[f"Change by {year}"] = f"{100 * (mid / t['past'][-1] - 1):+.0f}%" if known and t["past"][-1] else "–"
        rows.append(row)
    narrow = request is not None and "Mobi" in request.headers.get("user-agent", "")
    return draw(topics, log_scale, narrow), pl.DataFrame(rows) if rows else None, "\n\n".join(notes)


def ranking(field, smallest, years, order):
    d = forecasts.filter(pl.col("year") == LAST + int(years), pl.col("papers_now") >= smallest)
    if field != "All fields":
        d = d.filter(pl.col("field") == field)
    d = d.with_columns(change=100 * (pl.col("share") / pl.col("share_now") - 1))
    d = d.sort("change", descending=order == "Rising").unique("name", keep="first", maintain_order=True).head(50)
    year = LAST + int(years)
    return d.select(
        pl.col("name").alias("Topic"), pl.col("field").alias("Field"),
        pl.col("papers_now").cast(pl.Int64).alias(f"Papers in {LAST}"),
        pl.col("share_now").cast(pl.Float64).round(2).alias(f"Per 100,000 in {LAST}"),
        pl.col("share").cast(pl.Float64).round(2).alias(f"Per 100,000 in {year}"),
        pl.col("change").round(0).cast(pl.Int64).alias("Change, %"),
    )


ABOUT = (HERE / "about.md").read_text(encoding="utf8").replace("{topics}", f"{len(history):,}")

with gr.Blocks(title="SciTrends") as demo:
    gr.Markdown(f"# SciTrends\nHow popular will a research topic be in {END}? "
                f"Compare up to {MOST} topics from any science. Based on "
                "[Ofer, Kaufman and Linial, Heliyon 2024](https://doi.org/10.1016/j.heliyon.2023.e23781).")
    with gr.Tab("Compare topics"):
        with gr.Row(equal_height=True):
            box = gr.Textbox(EXAMPLES[0], label="Topics, separated by commas", scale=5, max_lines=2)
            button = gr.Button("Forecast", variant="primary", scale=1)
        gr.Examples(EXAMPLES, box, label="Examples")
        notes = gr.Markdown()
        plot = gr.Plot(show_label=False)
        log = gr.Checkbox(False, label="Log scale, to compare growth of small and large topics")
        table = gr.Dataframe(show_label=False, interactive=False, wrap=True, type="polars")
        gr.on([button.click, box.submit, log.change, demo.load], compare, [box, log], [plot, table, notes])
    with gr.Tab("Rising and falling"):
        with gr.Row():
            field = gr.Dropdown(["All fields", *FIELDS], value="All fields", label="Field")
            smallest = gr.Slider(10, 2000, 200, step=10, label=f"At least this many papers in {LAST}")
            years = gr.Radio([("5 years", 5), ("10 years", 10)], value=5, label="Forecast over")
            order = gr.Radio(["Rising", "Falling"], value="Rising", label="Show")
        top = gr.Dataframe(show_label=False, interactive=False, wrap=True, type="polars")
        gr.on([field.change, smallest.release, years.change, order.change, demo.load], ranking,
              [field, smallest, years, order], top)
    with gr.Tab("About"):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch()
