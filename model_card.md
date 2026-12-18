---
license: cc-by-nc-sa-4.0
library_name: pytorch
pipeline_tag: time-series-forecasting
tags: [scientometrics, bibliometrics, time-series-forecasting, tabular-regression, openalex]
datasets: [J0nasW/science-datalake]
---

# SciTrends v3

SciTrends forecasts how popular a research topic will be in each of the next ten years. Popularity is the topic's share of that year's papers, per 100,000. The final models are trained on data through 2025 and forecast 2026 to 2035 for 70,658 topics across all sciences.

Try it in the [demo](https://huggingface.co/spaces/GrimSqueaker/SciTrends). Code, data and the full evaluation are in [ddofer/Trends](https://github.com/ddofer/Trends/tree/v2). The method builds on [What's next? Forecasting scientific research trends](https://doi.org/10.1016/j.heliyon.2023.e23781) (Heliyon, 2024).

## Accuracy

Each model saw data only up to its start year and forecast the years after it. The test years were not used to choose the model.

Five years ahead, about 72,000 topics per start year:

| Model | Error, start 2015–2018 | Error, start 2019–2020 | Rise or fall correct |
|---|---|---|---|
| **SciTrends v3** | **1.64** | 1.90 | **64%** |
| SciTrends, past popularity only | 1.73 | **1.88** | 62% |
| Assume no change | 1.98 | 2.26 | |

Error is the mean absolute error in papers per 100,000. The last column is for start years 2015–2018. The model using past popularity only is the one behind topics you type into the demo; from 2019–2020 it matched the full model on this error, but was 2.8% worse on a log scale.

Against assuming no change, the five-year error is 17% lower from 2015–2018 (95% interval 15 to 18, resampling topics) and 16% lower from 2019–2020 (14 to 18). On a log scale, where small topics count as much as large ones, the gains are 11% and 10%. On topics the model never trained on, the error is 15% lower (12 to 18).

Life sciences gain most from 2015–2018 (23% lower error), then health sciences (20%), physical sciences (18%) and social sciences (12%).

Ten years ahead the error is 12% lower (11 to 14) and the direction is right 64% of the time, but only start year 2015 can be checked that far.

The 80% ranges are too narrow. They contained the outcome 75% of the time at five years and 70% at ten. The test years include COVID-19.

## Files

| File | Contents |
|---|---|
| `data/forecasts.parquet` | Forecast share with an 80% range for every listed topic and year. Start here. |
| `data/history.parquet` | Share of each listed topic, 1980 to 2025 |
| `listed/` | Model for listed topics, using every signal |
| `any_topic/` | Model for any other topic, using only its past popularity |
| `features.py`, `models.py`, `net.py` | Code to build the features and run the models |

```python
import polars as pl
from huggingface_hub import hf_hub_download

f = pl.read_parquet(hf_hub_download("GrimSqueaker/SciTrends", "data/forecasts.parquet"))
f.filter(pl.col("name") == "CRISPR").select("year", "low", "share", "high")
```

To forecast your own topic from its yearly counts, run this in a local copy of the repository:

```python
import numpy as np
from features import Panel, log_share, make_features
from net import Forecaster

papers = np.array([...], dtype=float)[None]  # papers on the topic, 1980 to 2024
totals = np.array([...], dtype=float)  # all papers, same years
panel = Panel(None, np.arange(1980, 2025), papers, log_share(papers, totals))
share = np.exp(Forecaster.load("any_topic").predict(make_features(panel, 2024), panel.y[:, -1]))
share[0]  # ten years (2025 to 2034) by low, middle, high
```

## How it works

Each model is one TabM network: 32 small networks that share most of their weights. It forecasts growth relative to the typical topic, for all ten years at once, with an 80% range. The `listed` model reads:

- the topic's past popularity, and that of its field and of the 15 topics closest in meaning
- grants and grant money, for the topic and its field
- patents citing its papers
- citations, reviews and preprints
- team size, international work and length of reference lists
- the share of papers with company authors, and how far the topic spreads across fields
- an embedding of its name

## Limits

- Topics are matched in English titles only, so counts are lower than a search of abstracts would give.
- The topic list reflects terms known today. Fields without a name yet are missing.
- Some jumps come from changes in how papers are indexed, not from research interest. Check the history before relying on an extreme forecast.
- Forecasts describe attention, not quality or importance. Do not use them alone to decide on funding or careers.

## Data and licence

Built from release `v2026.10` of the [Science Data Lake](https://huggingface.co/datasets/J0nasW/science-datalake) (OpenAlex papers and grants) and [Reliance on Science](https://relianceonscience.org) patent citations. Non-commercial use only, under CC BY-NC-SA 4.0.

## Cite

If you use SciTrends, please cite the paper, published in Heliyon (Cell Press) and open access on [cell.com](https://www.cell.com/heliyon/fulltext/S2405-8440%2823%2910989-3):

> Ofer D, Kaufman H, Linial M. What's next? Forecasting scientific research trends. *Heliyon* 10(1), e23781 (2024). https://doi.org/10.1016/j.heliyon.2023.e23781

```bibtex
@article{ofer2024whatsnext,
  title     = {What's next? Forecasting scientific research trends},
  author    = {Ofer, Dan and Kaufman, Hadasah and Linial, Michal},
  journal   = {Heliyon},
  publisher = {Cell Press},
  volume    = {10},
  number    = {1},
  pages     = {e23781},
  year      = {2024},
  doi       = {10.1016/j.heliyon.2023.e23781}
}
```

The paper describes the first version. This version uses a newer model and more data.
