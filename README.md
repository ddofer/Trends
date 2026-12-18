# SciTrends: forecasting scientific research trends

SciTrends forecasts how popular a research topic will be in each of the next ten years. Popularity is the topic's share of that year's papers, per 100,000. This is version 3 of the code for [What's next? Forecasting scientific research trends](https://doi.org/10.1016/j.heliyon.2023.e23781) (Heliyon, 2024).

It covers 70,658 topics across all sciences, up from 125 in PubMed, and can also forecast any other topic from its yearly counts.

Try it in the [demo](https://huggingface.co/spaces/GrimSqueaker/SciTrends), or download the [models and forecasts](https://huggingface.co/GrimSqueaker/SciTrends) from Hugging Face.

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

### In original units

Popularity in papers per 100,000, start years 2015–2018. Each cell shows SciTrends v3 / lag-1. Lag-1 repeats the last known year, the same as "no change".

| Topics | Years ahead | MAE | R² | MAPE | Median % error |
|---|---|---|---|---|---|
| All | 1 | **0.52** / 0.59 | 0.998 / 0.998 | **17%** / 19% | **11%** / 12% |
| All | 5 | **1.64** / 1.98 | **0.944** / 0.927 | **33%** / 38% | **20%** / 23% |
| All | 10 | **3.02** / 3.45 | **0.901** / 0.860 | **60%** / 77% | **31%** / 35% |
| Paper's 125 | 1 | **2.8** / 3.6 | **0.983** / 0.971 | **9%** / 11% | **6%** / 8% |
| Paper's 125 | 5 | **13.9** / 17.6 | **0.746** / 0.606 | **21%** / 26% | **15%** / 18% |
| Paper's 125 | 10 | **30.4** / 33.0 | **0.310** / 0.252 | **32%** / 42% | **26%** / 32% |

As paper counts, the average error five years ahead is 111 papers a year, against 133 for lag-1, when shares are multiplied by each year's actual number of papers.

R² is high for every model because large topics stay large, so MAE and percentage error say more. Very small topics inflate MAPE. The ten-year rows rest on start year 2015 alone, with 111 of the paper's topics. From 2019–2020, five years ahead, R² is 0.932 against 0.926 for lag-1, while the model using past popularity only reaches 0.960.

All horizons, groups and models are in [results/test_scores.csv](results/test_scores.csv) and [results/test_gains.csv](results/test_gains.csv).

## Method

One [TabM](https://github.com/yandex-research/tabm) network, an ensemble of 32 small networks that share most weights, forecasts all ten years at once with an 80% range. It predicts growth since the start year, measured against the typical topic. It learns from every start year since 1990, and reads:

- the topic's past popularity, and that of its field and of the 15 topics closest in meaning
- grants and grant money, for the topic and its field
- patents citing its papers
- citations, reviews and preprints
- team size, international work and length of reference lists
- the share of papers with company authors, and how far the topic spreads across fields
- an embedding of its name

A second network uses past popularity alone, for topics outside the list.

### What each signal adds

Most of the skill comes from a topic's own history. Together, the other signals cut the five-year log error by a further 2.3% on the test years from 2015–2018 and 2.8% from 2019–2020. They help most in social sciences, and did not help health sciences from 2019–2020.

On the tuning years, leaving one group out of a smaller 8-member network raised the five-year log error by:

| Group left out | Change in error |
|---|---|
| Grants and grant money, for the topic and its field | +3.0% |
| Text embedding of the name | +1.1% |
| Popularity of the field | +0.9% (+2.2% at ten years) |
| Similar topics | +0.5% |
| Citations | +0.2% |
| Patents | 0.0% |
| Team size, international work, reference lists | −0.1% |
| Reviews and preprints | −0.5% |
| Company authors and spread across fields | −0.7% |

Repeat runs of a 16-member network differed by 0.5%, and smaller ones vary more, so treat differences under 1% as uncertain. In the full network, leaving out the last two groups made the forecasts 0.4% worse, and leaving out the last two plus patents and team size 0.1% worse. These signals add little, and are kept because they do no harm.

These did not help on the tuning years: pretrained time-series models (Chronos-2 and Chronos-3), even fine-tuned on these topics; larger or biomedical text encoders in place of `bge-small-en-v1.5`; averaging several runs; fewer training passes. Networks of 16 or 8 members train two to four times faster, but are about 1% and 2% less accurate.

## Use it

Forecasts for 2026 to 2035 are in `data/forecasts.parquet`:

```python
import polars as pl
pl.read_parquet("data/forecasts.parquet").filter(pl.col("name") == "CRISPR")
```

To rebuild everything (under 50 GB on disk, an NVIDIA GPU is required for training):

```bash
uv venv --python 3.12
uv pip install --torch-backend=auto -r pyproject.toml --group dev
python build_data.py fetch
python build_data.py count
python train.py test
python train.py report
python train.py forecast
pytest
```

Tested on Windows with Python 3.12, PyTorch 2.14, Chronos 3.0, TabM 0.0.3, CatBoost 1.2.10 and Polars 2.2.

To run the demo on your computer, after `python train.py forecast`:

```bash
python publish.py
cd dist/space
uv run --no-project --python 3.12 --with-requirements requirements.txt --with gradio==6.34.0 python app.py
```

| File | Purpose |
|---|---|
| `build_data.py` | Download the source tables and count papers, citations, grants and patents per topic and year |
| `features.py` | Yearly panel and model features |
| `net.py` | The network: training, saving and forecasting |
| `models.py` | Reference models |
| `evaluate.py` | Backtest and scores |
| `experiments.py` | Comparisons behind the final choice |
| `train.py` | Final test, final models and forecasts |
| `space/` | Demo |
| `publish.py` | Assemble the Hugging Face model and demo |
| `archive/` | Notebooks and data from the 2024 paper |

## Data

Everything comes from release `v2026.10` of the [Science Data Lake](https://huggingface.co/datasets/J0nasW/science-datalake): OpenAlex papers and grants, topic vocabularies, and patent citations from [Reliance on Science](https://relianceonscience.org) (CC BY-NC). The data lake is licensed CC BY-NC-SA 4.0, so the derived files in `data/` are too.

- **Topics** are OpenAlex topics and keywords, and terms from computer science, medical, physics, economics, agriculture and other vocabularies that appear in at least 150 titles.
- **Not papers:** OpenAlex types some dictionary entries, attached files and front matter as papers. They are removed by title.
- **Grant money** is in US dollars at fixed 2020 rates. Each grant is capped at that year's 99th percentile of NIH and NSF grants, so one large centre cannot outweigh a field.
- **The demo** counts unlisted topics in the live OpenAlex database. `space/live.py` corrects for the yearly difference between that database and the release used here.

## Limits

- Topics are matched in English titles only, not abstracts. Singular and plural forms are merged, so "epigenetics" also counts "epigenetic".
- The topic list reflects terms known today, so fields that do not have a name yet are missing. Some entries are ordinary words, such as "Synergistic".
- Patents are US only and end in 2023. The newest grants are still being added.
- Some topics jump for indexing reasons, not research interest. Check the history before relying on an extreme forecast.
- When a whole field changes direction, as computer science did after 2008, most of its topics are wrong together.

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
