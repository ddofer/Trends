---
title: SciTrends
emoji: 📈
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: cc-by-nc-sa-4.0
models: [GrimSqueaker/SciTrends]
short_description: Forecast how popular research topics will be
---

Past and forecast popularity of research topics across all sciences. Method, accuracy and data:
[ddofer/Trends](https://github.com/ddofer/Trends/tree/v2).

Topics that are not in the prepared list are counted live in [OpenAlex](https://openalex.org), which allows about 100
such lookups a day without a key. To allow more, add a free OpenAlex key as the Space secret `OPENALEX_API_KEY`.

Please cite: Ofer D, Kaufman H, Linial M. What's next? Forecasting scientific research trends. *Heliyon* (Cell Press) 10(1), e23781 (2024). https://doi.org/10.1016/j.heliyon.2023.e23781
