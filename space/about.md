SciTrends forecasts the popularity of {topics} research topics, and can count and forecast any other topic you type.

**What the numbers mean.** Popularity is how many of every 100,000 English papers published that year name the topic in their title. Dotted lines are forecasts. The shaded band is the likely range.

**How accurate it is.** Tested on past years it had not seen, forecasts five years ahead had a 17% lower error than assuming nothing changes, and were right about rise or fall 64% of the time. The real value fell inside the likely range about 75% of the time at five years and 70% at ten.

**What the forecast uses.** For listed topics: past popularity, the popularity of the field and of similar topics, grants and their amounts, patents, citations, reviews, preprints and who writes the papers. For other topics: past popularity alone, counted in [OpenAlex](https://openalex.org) when you ask.

**Read with care.**
- Some listed entries are ordinary words, such as "Synergistic", not research topics.
- Only titles are searched, so counts are lower than in a search of full papers.
- Some jumps come from changes in how papers are indexed, not from research interest. Check the history before relying on an extreme forecast.
- A forecast is about attention, not quality or importance.

**Please cite.** If you use SciTrends, please cite the paper, published in Heliyon (Cell Press) and open access on [cell.com](https://www.cell.com/heliyon/fulltext/S2405-8440%2823%2910989-3):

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

The paper describes the first version. This site uses a newer model and more data.

Models and forecasts to download: [GrimSqueaker/SciTrends](https://huggingface.co/GrimSqueaker/SciTrends). Code: [ddofer/Trends](https://github.com/ddofer/Trends/tree/v2). Data: OpenAlex through the [Science Data Lake](https://huggingface.co/datasets/J0nasW/science-datalake), and [Reliance on Science](https://relianceonscience.org) patent citations. Non-commercial use, CC BY-NC-SA 4.0.
