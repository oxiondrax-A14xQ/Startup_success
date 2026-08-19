"""
Build data/startups.csv from real, external data sources:

  1. Crunchbase 2015 data export (companies.csv, rounds.csv, investments.csv)
     https://github.com/notpeter/crunchbase-data
     CC-BY-NC 4.0 -- non-commercial use only.

  2. Our World in Data CO2 & energy dataset (owid_co2_data.csv), which
     includes GDP and population by country/year sourced from the World
     Bank / Maddison Project Database.
     https://github.com/owid/co2-data -- CC BY 4.0.

This script is a one-time ETL step, kept separate from src/train.py so that
re-training never silently re-derives the dataset -- data/startups.csv is
checked into the repo as the single source of truth.

Label definition
-----------------
The raw Crunchbase `status` field has four values: operating, acquired,
ipo, closed. We turn this into a binary `success` target as follows:

  acquired / ipo                          -> success = 1  (realized exit)
  closed                                  -> success = 0  (failure)
  operating, founded >= 2 yrs before the
    snapshot date (2015-12-04)            -> success = 1  (survival milestone)
  operating, founded < 2 yrs before the
    snapshot date                         -> dropped (outcome not yet
                                              knowable)

Feature engineering
--------------------
Beyond the original industry/country/founded_year/funding_total_usd/
funding_rounds/investor_count, this version adds, all derived from real
recorded data (no synthetic values):

  Company-level (from companies.csv):
    - num_categories        : how many category tags the company lists
    - state_code, region     : sub-country geography (US-heavy but present
                                for other countries too)
    - time_to_first_funding_days : days from founding to first funding round
    - funding_span_days     : days between first and last funding round
    - avg_round_size_usd    : funding_total_usd / funding_rounds

  Round-level (from rounds.csv, aggregated per company):
    - num_round_types       : diversity of financing instruments used
    - has_seed, has_venture, has_angel, has_private_equity,
      has_debt_financing, has_grant, has_equity_crowdfunding,
      has_convertible_note  : binary flags per financing instrument

  Investor-level (from investments.csv, aggregated per company):
    - investor_count        : distinct investors
    - foreign_investor_pct  : share of investors headquartered in a
                               different country than the company

  Country/year macro (from owid_co2_data.csv, joined on country + founded
  year, falling back to the nearest available year for that country):
    - gdp_per_capita_usd    : GDP per capita in the company's home country
                               in its founding year
    - population            : home-country population in its founding year
"""

import numpy as np
import pandas as pd

RAW_DIR = "data_raw"
SNAPSHOT_DATE = pd.Timestamp("2015-12-04")
SURVIVAL_YEARS = 2
MIN_FOUNDED_YEAR = 1990
MAX_FOUNDED_YEAR = SNAPSHOT_DATE.year

ROUND_TYPES = [
    "seed",
    "venture",
    "angel",
    "private_equity",
    "debt_financing",
    "grant",
    "equity_crowdfunding",
    "convertible_note",
]


def load_companies() -> pd.DataFrame:
    df = pd.read_csv(f"{RAW_DIR}/companies.csv")

    df["founded_at"] = pd.to_datetime(df["founded_at"], errors="coerce")
    df["first_funding_at"] = pd.to_datetime(df["first_funding_at"], errors="coerce")
    df["last_funding_at"] = pd.to_datetime(df["last_funding_at"], errors="coerce")
    df["founded_year"] = df["founded_at"].dt.year

    df["funding_total_usd"] = pd.to_numeric(
        df["funding_total_usd"].replace("-", np.nan), errors="coerce"
    )

    categories = df["category_list"].fillna("Unknown").str.split("|")
    df["industry"] = categories.str[0].str.strip().replace("", "Unknown")
    df["num_categories"] = categories.apply(len)

    df["country"] = df["country_code"].fillna("Unknown")
    df["state_code"] = df["state_code"].fillna("Unknown")
    df["region"] = df["region"].fillna("Unknown")

    df["time_to_first_funding_days"] = (
        df["first_funding_at"] - df["founded_at"]
    ).dt.days
    df["funding_span_days"] = (
        df["last_funding_at"] - df["first_funding_at"]
    ).dt.days
    df["avg_round_size_usd"] = df["funding_total_usd"] / df["funding_rounds"].replace(0, np.nan)

    # A small number of records have implausible dates (funding recorded
    # before founding, or century-scale gaps) -- almost certainly data
    # entry errors in the source export rather than real outliers. Treat
    # values outside a 0-10-year window as missing rather than dropping
    # the whole row or letting a -300,000-day outlier distort the model.
    for col in ["time_to_first_funding_days", "funding_span_days"]:
        df.loc[(df[col] < 0) | (df[col] > 3650), col] = np.nan

    return df


def load_round_features() -> pd.DataFrame:
    rounds = pd.read_csv(
        f"{RAW_DIR}/rounds.csv",
        usecols=["company_permalink", "funding_round_type"],
    )
    dummies = pd.get_dummies(rounds["funding_round_type"])
    dummies["company_permalink"] = rounds["company_permalink"]
    agg = dummies.groupby("company_permalink").max()  # any round of that type ever?
    agg = agg.reindex(columns=ROUND_TYPES, fill_value=0)
    agg.columns = [f"has_{c}" for c in agg.columns]
    agg = agg.astype(int)

    diversity = (
        rounds.groupby("company_permalink")["funding_round_type"]
        .nunique()
        .rename("num_round_types")
    )
    return agg.join(diversity, how="outer")


def load_investor_features() -> pd.DataFrame:
    inv = pd.read_csv(
        f"{RAW_DIR}/investments.csv",
        usecols=["company_permalink", "investor_name", "company_country_code", "investor_country_code"],
    )
    investor_count = inv.groupby("company_permalink")["investor_name"].nunique().rename("investor_count")

    inv["is_foreign"] = (
        inv["investor_country_code"].fillna("UNK") != inv["company_country_code"].fillna("UNK")
    )
    foreign_pct = inv.groupby("company_permalink")["is_foreign"].mean().rename("foreign_investor_pct")

    return pd.concat([investor_count, foreign_pct], axis=1)


def load_country_year_macro() -> pd.DataFrame:
    owid = pd.read_csv(
        f"{RAW_DIR}/owid_co2_data.csv",
        usecols=["iso_code", "year", "population", "gdp"],
    )
    owid = owid.dropna(subset=["iso_code"])
    owid = owid[owid["iso_code"].str.len() == 3]  # drop aggregate regions (e.g. "OWID_WRL")
    owid["gdp_per_capita_usd"] = owid["gdp"] / owid["population"]
    return owid.rename(columns={"iso_code": "country", "year": "founded_year"})[
        ["country", "founded_year", "gdp_per_capita_usd", "population"]
    ]


def attach_macro(df: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Join each company to its home country's GDP/population in its
    founding year, falling back to the nearest year available for that
    country (macro coverage starts/ends at different years per country)."""
    exact = df.merge(macro, on=["country", "founded_year"], how="left")

    missing_mask = (
        exact["gdp_per_capita_usd"].isna()
        & (exact["country"] != "Unknown")
        & exact["founded_year"].notna()
    )
    if missing_mask.any():
        missing_rows = exact.loc[missing_mask, ["country", "founded_year"]].reset_index()
        missing_rows["founded_year"] = missing_rows["founded_year"].astype(float)
        missing_rows = missing_rows.sort_values("founded_year")
        macro_sorted = macro.copy()
        macro_sorted["founded_year"] = macro_sorted["founded_year"].astype(float)
        macro_sorted = macro_sorted.sort_values("founded_year")

        nearest = pd.merge_asof(
            missing_rows,
            macro_sorted,
            on="founded_year",
            by="country",
            direction="nearest",
        ).set_index("index")

        exact.loc[nearest.index, "gdp_per_capita_usd"] = nearest["gdp_per_capita_usd"]
        exact.loc[nearest.index, "population"] = nearest["population"]

    return exact


def label_success(df: pd.DataFrame) -> pd.Series:
    years_operating = SNAPSHOT_DATE.year - df["founded_year"]
    success = pd.Series(np.nan, index=df.index)
    success[df["status"].isin(["acquired", "ipo"])] = 1
    success[df["status"] == "closed"] = 0
    operating_mask = df["status"] == "operating"
    success[operating_mask & (years_operating >= SURVIVAL_YEARS)] = 1
    return success


def main():
    companies = load_companies()
    round_features = load_round_features()
    investor_features = load_investor_features()
    macro = load_country_year_macro()

    companies = companies.merge(round_features, left_on="permalink", right_index=True, how="left")
    companies = companies.merge(investor_features, left_on="permalink", right_index=True, how="left")

    round_cols = [f"has_{t}" for t in ROUND_TYPES] + ["num_round_types"]
    companies[round_cols] = companies[round_cols].fillna(0)
    companies["investor_count"] = companies["investor_count"].fillna(0).astype(int)
    companies["foreign_investor_pct"] = companies["foreign_investor_pct"].fillna(0.0)

    companies = attach_macro(companies, macro)

    companies["success"] = label_success(companies)

    keep_cols = [
        "industry",
        "num_categories",
        "country",
        "state_code",
        "region",
        "founded_year",
        "funding_total_usd",
        "funding_rounds",
        "avg_round_size_usd",
        "time_to_first_funding_days",
        "funding_span_days",
        "num_round_types",
        *[f"has_{t}" for t in ROUND_TYPES],
        "investor_count",
        "foreign_investor_pct",
        "gdp_per_capita_usd",
        "population",
        "success",
    ]
    clean = companies[keep_cols].copy()

    before = len(clean)
    clean = clean.dropna(subset=["success", "founded_year", "funding_total_usd"])
    clean = clean[
        (clean["founded_year"] >= MIN_FOUNDED_YEAR)
        & (clean["founded_year"] <= MAX_FOUNDED_YEAR)
        & (clean["funding_total_usd"] >= 0)
    ]
    clean["founded_year"] = clean["founded_year"].astype(int)
    clean["success"] = clean["success"].astype(int)
    after = len(clean)

    clean.to_csv("data/startups.csv", index=False)

    print(f"Loaded {before:,} raw companies -> kept {after:,} after cleaning/labeling.")
    print(f"Columns ({len(clean.columns)}): {list(clean.columns)}")
    print(f"Success rate in cleaned data: {clean['success'].mean():.1%}")
    print(f"gdp_per_capita_usd coverage: {clean['gdp_per_capita_usd'].notna().mean():.1%}")
    print("Wrote data/startups.csv")


if __name__ == "__main__":
    main()
