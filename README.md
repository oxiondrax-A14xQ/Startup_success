# VentureLens — Startup Success Model (real data, expanded)

An end-to-end app estimating a startup's probability of a **recorded
positive outcome**, trained on real, historical data from two independent
public sources, with a Streamlit dashboard for both prediction and
exploratory visual analysis.

## Data sources

1. **[2015 Crunchbase data export](https://github.com/notpeter/crunchbase-data)**
   — companies, funding rounds, and investments for ~66k startups.
   CC-BY-NC 4.0 (non-commercial use only, per Crunchbase's Terms of
   Service).
2. **[Our World in Data CO2 & energy dataset](https://github.com/owid/co2-data)**
   — used here only for its GDP and population columns, by country and
   year (originally World Bank / Maddison Project Database sourced).
   CC BY 4.0. Joined onto each company by home country and founding year.

`src/data_prep.py` is the ETL step that turns the raw exports in
`data_raw/` (not included in this bundle — see "Rebuilding the dataset"
below) into the cleaned, feature-engineered `data/startups.csv` that's
checked in.

## Features (25 columns)

| Group | Features |
|---|---|
| Company fundamentals | `industry`, `num_categories`, `country`, `state_code`, `region`, `founded_year` |
| Funding scale | `funding_total_usd`, `funding_rounds`, `avg_round_size_usd` |
| Funding timing | `time_to_first_funding_days`, `funding_span_days` |
| Financing mix | `num_round_types`, `has_seed`, `has_venture`, `has_angel`, `has_private_equity`, `has_debt_financing`, `has_grant`, `has_equity_crowdfunding`, `has_convertible_note` |
| Investors | `investor_count`, `foreign_investor_pct` |
| Home-country macro | `gdp_per_capita_usd`, `population` |
| Target | `success` (0/1) |

All features are point-in-time or derivable from records that existed
before the outcome — nothing that would only be known after the fact.

## Label & class balance

The raw `status` field has four values: `operating`, `acquired`, `ipo`,
`closed`. `success` is derived as:

| status | rule | success |
|---|---|---|
| acquired / ipo | always | 1 |
| closed | always | 0 |
| operating | founded ≥ 2 years before the Dec 2015 snapshot | 1 (survival milestone) |
| operating | founded < 2 years before the snapshot | **dropped** — outcome not yet knowable |

After cleaning, **~36,500 companies** remain and the label is
**imbalanced (~91% success)** — most tracked startups in this kind of
dataset are still operating. The model is evaluated on ROC-AUC, PR-AUC,
and Brier score rather than accuracy, since accuracy alone would look
good just by predicting the majority class.

## Model

`src/train.py` trains and compares two candidates on a **time-based
holdout** (the newest 20% of founding years, not a random split) and
keeps whichever has the higher ROC-AUC:

- **Random Forest** with isotonic probability calibration (currently
  wins: ROC-AUC ≈ 0.80 vs. ≈ 0.76 for the baseline)
- **Logistic Regression** — an interpretable baseline

Both models' metrics, ROC curves, and confusion matrices are saved to
`models/metadata.joblib` and rendered in the dashboard's **Model** tab, so
the comparison is visible, not just asserted.

## Rebuilding the dataset

`data_raw/` (the original Crunchbase + OWID CSVs) isn't included in this
bundle — the Crunchbase license is non-commercial/redistribution-sensitive
beyond what's needed to run this demo. To rebuild from scratch:

```bash
mkdir data_raw
# From notpeter/crunchbase-data:
curl -o data_raw/companies.csv https://raw.githubusercontent.com/notpeter/crunchbase-data/master/companies.csv
curl -o data_raw/rounds.csv https://raw.githubusercontent.com/notpeter/crunchbase-data/master/rounds.csv
curl -o data_raw/investments.csv https://raw.githubusercontent.com/notpeter/crunchbase-data/master/investments.csv
# From owid/co2-data:
curl -o data_raw/owid_co2_data.csv https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv

python -m src.data_prep   # data_raw/*.csv -> data/startups.csv
python -m src.train       # data/startups.csv -> models/*.joblib
```

(`data/startups.csv`, the cleaned/derived output, **is** included, so you
don't need to do this just to run the app.)

## Run locally

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python -m src.train
uvicorn api.main:app --reload --port 8000
streamlit run dashboard/app.py
```

Or run both services with Docker:

```bash
docker compose up --build
```

Open Streamlit at `http://localhost:8501` and the API docs at
`http://localhost:8000/docs`.

## Dashboard

Three tabs:

- **Predict** — fill in a startup's features, get a calibrated probability,
  risk label, and a peer-comparison bar chart (industry+country success
  rate vs. overall).
- **Data Insights** — success rate by industry (bar), by country
  (choropleth map), founding volume & success rate over time (combo
  chart), and funding size vs. success rate (bar).
- **Model** — model comparison table, ROC curves for both candidates,
  confusion matrix, and a feature-importance chart.

## API

`POST /predict` returns a calibrated probability, risk label, and peer
stats. `GET /industries` lists valid categories. `GET /stats/model`,
`/stats/industries`, `/stats/countries`, `/stats/timeline`, and
`/stats/funding` back the dashboard's charts and can be queried directly
too (e.g. `curl localhost:8000/stats/industries`).

## Limitations

- **Old snapshot**: Crunchbase data is from December 2015; nothing about a
  company's trajectory since then is reflected. The OWID macro data is
  more current but only used for the company's founding-year context.
- **Reporting bias**: Crunchbase is self-reported/community-maintained and
  skews toward VC-backed, US/English-speaking startups. "Closed" is almost
  certainly under-reported relative to reality.
- **Survival ≠ success**: treating "still operating after 2 years" as a
  success is a simplification — see the Label section above.
- **Some engineered dates are noisy**: a small share of raw funding dates
  predate the recorded founding date (data-entry errors in the source
  export); `time_to_first_funding_days` and `funding_span_days` outside a
  0–10-year window are treated as missing rather than used as-is.
- **Associations, not causation**: predictions and feature importances are
  statistical patterns in historical data, not causal claims, forecasts,
  or investment advice.
