# SciTrends: forecasting scientific research trends

SciTrends forecasts how popular a research topic will be up to six years ahead. Popularity is the topic's share of that year's papers, per 100,000. This is version 2 of the code for [What's next? Forecasting scientific research trends](https://doi.org/10.1016/j.heliyon.2023.e23781) (Heliyon, 2024).

Version 2 covers 53,000 topics across all of science, up from 125 in PubMed, and adds grants, patents and related topics as signals.

## Accuracy

Each model saw data only up to 2015, 2016, 2017 or 2018 and forecast the following years. These years were not used to choose the model.

Five years ahead, about 52,000 topics per start year:

| Model | Mean absolute error | Log error | Rise or fall correct |
|---|---|---|---|
| **SciTrends v2** | **1.48** | **0.297** | **62%** |
| Chronos-2, fine-tuned on these topics | 1.49 | 0.304 | 61% |
| Chronos-2, as released | 1.63 | 0.336 | 59% |
| Assume no change | 1.65 | 0.328 | |
| AutoETS | 2.14 | 0.364 | 54% |
| CatBoost predicting the popularity level | 2.17 | 0.436 | 55% |

- Against "no change", v2's log error is 9.5% lower (95% interval 9.2 to 9.8, resampling topics).
- On the paper's original topics it is 18.6% lower (11.0 to 25.7), and the direction is right 72% of the time.
- On topics the model never trained on it is 9.8% lower (9.1 to 10.4).

All horizons and groups are in [results/test_scores.csv](results/test_scores.csv), and the comparisons used to choose the model, on forecasts for 2005 to 2014, are in [results/tuning_scores.csv](results/tuning_scores.csv). Those comparisons were run before records that are not papers were removed (see Data).

## Method

The forecast is the average of two CatBoost models. One uses the topic's own history and grants. The other also uses:

- the share of review articles
- US patents citing the topic's papers
- the popularity and funding of the parent topic, subfield, field and domain
- the popularity of the 15 topics closest in meaning, and an embedding of the topic's name

Both predict log growth from the start year, measured against the typical topic that year. Ranges come from the errors of earlier forecasts for topics of similar size.

## Use it

Forecasts for 51,192 topics from 2025 to 2030 are in `data/forecasts.parquet`:

```python
import polars as pl
pl.read_parquet("data/forecasts.parquet").filter(pl.col("name") == "CRISPR")
```

To rebuild everything (about 14 GB on disk; an NVIDIA GPU is required for training):

```bash
uv venv --python 3.12
uv pip install --torch-backend=auto -r pyproject.toml --group dev
python build_data.py fetch
python build_data.py count
python train.py test-cpu
python train.py test-gpu
python train.py report
python train.py forecast
pytest
```

Tested on Windows with Python 3.12, PyTorch 2.13, CatBoost 1.2.10, Chronos 2.3.2 and Polars 2.2.

| File | Purpose |
|---|---|
| `build_data.py` | Download the source tables and count papers, reviews, grants and patents per topic and year |
| `features.py` | Yearly panel and model features |
| `models.py` | Forecasting models |
| `evaluate.py` | Backtest and scores |
| `experiments.py` | Model comparisons behind the final choice |
| `train.py` | Final test and forecasts |
| `archive/` | Notebooks and data from the 2024 paper |

## Data

Everything comes from release `v2026.10` of the [Science Data Lake](https://huggingface.co/datasets/J0nasW/science-datalake): OpenAlex papers and grants, and patent citations from [Reliance on Science](https://relianceonscience.org) (CC BY-NC). The data lake is licensed CC BY-NC-SA 4.0, so the derived files in `data/` are too.

OpenAlex types some records as papers that are not: dictionary entries, figure and data files attached to papers, and front matter such as "Preface". They are removed by title. In 2023 they were about 9% of the English records, against about 2% in other recent years.

## Limits

- Topics are matched in English titles only, not abstracts. Singular and plural forms are merged, so "epigenetics" also counts "epigenetic".
- The 80% ranges contained the outcome 74% of the time at five years, so treat them as slightly narrow. The test years include COVID-19.
- Grants are NIH and NSF only. Patents are US only and end in 2023.
- The topic list reflects terms known today, so fields that do not have a name yet are missing.
- A few OpenAlex topics jump for indexing reasons rather than research interest. Check the history before relying on an extreme forecast.

## Cite

```
Ofer D, Kaufman H, Linial M. What's next? Forecasting scientific research trends.
Heliyon, 2024; 10: e23781. https://doi.org/10.1016/j.heliyon.2023.e23781
```
