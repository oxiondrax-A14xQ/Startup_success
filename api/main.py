"""
VentureLens API -- serves the trained startup-success model plus the
aggregate statistics the dashboard uses to render charts.

POST /predict     -- probability + risk label + peer stats for one startup
GET  /industries   -- valid industry/country categories (keeps dashboard
                       dropdowns in sync with what the model was trained on)
GET  /stats/model         -- model comparison metrics, ROC curve, feature
                              importances (for the "Model" tab)
GET  /stats/industries     -- success rate by industry
GET  /stats/countries      -- success rate by country
GET  /stats/timeline       -- founding volume / success rate / funding by year
GET  /stats/funding        -- success rate by funding-size decile
"""

from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/model.joblib")
METADATA_PATH = Path("models/metadata.joblib")

app = FastAPI(
    title="VentureLens API",
    description=(
        "Predicts a probability of recorded startup success (acquisition, "
        "IPO, or multi-year survival) from point-in-time company features, "
        "plus aggregate statistics for visual analysis. Trained on the "
        "2015 Crunchbase data export (CC-BY-NC, non-commercial use only) "
        "enriched with Our World in Data country-year GDP/population "
        "(CC-BY). Predictions are statistical associations, not causal "
        "claims or investment advice."
    ),
    version="3.0.0",
)

_model = None
_metadata = None


def get_model():
    global _model, _metadata
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model not found. Run `python -m src.train` first.",
            )
        _model = joblib.load(MODEL_PATH)
        _metadata = joblib.load(METADATA_PATH)
    return _model, _metadata


class PredictRequest(BaseModel):
    industry: str = Field(..., description="Primary industry / category tag")
    country: str = Field(..., description="ISO3 country code, e.g. USA, GBR, IND")
    founded_year: int = Field(..., ge=1990, le=2035)
    total_funding_usd: float = Field(..., ge=0)
    funding_rounds: int = Field(..., ge=0)
    investor_count: int = Field(..., ge=0)
    num_categories: int = Field(1, ge=1, description="How many industry tags the company lists")
    time_to_first_funding_days: Optional[float] = Field(
        None, ge=0, description="Days from founding to first funding round"
    )
    funding_span_days: Optional[float] = Field(
        None, ge=0, description="Days between first and last funding round"
    )
    foreign_investor_pct: float = Field(0.0, ge=0, le=1, description="Share of investors HQ'd abroad")
    has_seed: bool = False
    has_venture: bool = False
    has_angel: bool = False
    has_private_equity: bool = False
    has_debt_financing: bool = False
    has_grant: bool = False
    has_equity_crowdfunding: bool = False
    has_convertible_note: bool = False


class PeerStats(BaseModel):
    industry_bucket: str
    country_bucket: str
    peer_success_rate: Optional[float]
    peer_n: Optional[int]
    overall_success_rate: float


class PredictResponse(BaseModel):
    probability: float
    risk_label: str
    peer_stats: PeerStats


def risk_label(p: float) -> str:
    if p >= 0.75:
        return "Lower risk"
    if p >= 0.5:
        return "Moderate risk"
    if p >= 0.25:
        return "Elevated risk"
    return "High risk"


def bucket(value: str, valid_values: list[str]) -> str:
    return value if value in valid_values else "Other"


@app.get("/health")
def health():
    model_ready = MODEL_PATH.exists() and METADATA_PATH.exists()
    return {"status": "ok", "model_ready": model_ready}


@app.get("/industries")
def industries():
    _, metadata = get_model()
    return {
        "industries": metadata["valid_industries"],
        "countries": metadata["valid_countries"],
    }


@app.get("/stats/model")
def stats_model():
    _, metadata = get_model()
    return {
        "model_name": metadata["model_name"],
        "model_comparison": metadata["model_comparison"],
        "feature_importances": metadata["feature_importances"],
        "n_training_rows": metadata["n_training_rows"],
        "cutoff_year": metadata["cutoff_year"],
        "overall_success_rate": metadata["overall_success_rate"],
    }


@app.get("/stats/industries")
def stats_industries():
    _, metadata = get_model()
    return metadata["industry_stats"]


@app.get("/stats/countries")
def stats_countries():
    _, metadata = get_model()
    return metadata["country_stats"]


@app.get("/stats/timeline")
def stats_timeline():
    _, metadata = get_model()
    return metadata["year_trend"]


@app.get("/stats/funding")
def stats_funding():
    _, metadata = get_model()
    return metadata["funding_vs_success"]


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model, metadata = get_model()

    industry_bucket = bucket(req.industry, metadata["valid_industries"])
    country_bucket = bucket(req.country, metadata["valid_countries"])

    row = {
        "founded_year": req.founded_year,
        "funding_total_usd": req.total_funding_usd,
        "funding_rounds": req.funding_rounds,
        "avg_round_size_usd": req.total_funding_usd / req.funding_rounds if req.funding_rounds else None,
        "time_to_first_funding_days": req.time_to_first_funding_days,
        "funding_span_days": req.funding_span_days,
        "num_round_types": sum(
            [
                req.has_seed,
                req.has_venture,
                req.has_angel,
                req.has_private_equity,
                req.has_debt_financing,
                req.has_grant,
                req.has_equity_crowdfunding,
                req.has_convertible_note,
            ]
        ),
        "num_categories": req.num_categories,
        "investor_count": req.investor_count,
        "foreign_investor_pct": req.foreign_investor_pct,
        "gdp_per_capita_usd": None,
        "population": None,
        "has_seed": int(req.has_seed),
        "has_venture": int(req.has_venture),
        "has_angel": int(req.has_angel),
        "has_private_equity": int(req.has_private_equity),
        "has_debt_financing": int(req.has_debt_financing),
        "has_grant": int(req.has_grant),
        "has_equity_crowdfunding": int(req.has_equity_crowdfunding),
        "has_convertible_note": int(req.has_convertible_note),
        "industry": industry_bucket,
        "country": country_bucket,
    }

    # gdp_per_capita_usd / population aren't collected from the caller (a
    # single startup doesn't carry country macro data); the pipeline's
    # median imputer fills them, same as it does for any other missing
    # numeric feature at training time.
    df_row = pd.DataFrame([row])
    probability = float(model.predict_proba(df_row)[0, 1])

    peer_rows = [
        p
        for p in metadata["peer_stats"]
        if p["industry"] == industry_bucket and p["country"] == country_bucket
    ]
    if peer_rows:
        peer = peer_rows[0]
        peer_success_rate = float(peer["success_rate"])
        peer_n = int(peer["n"])
    else:
        peer_success_rate = None
        peer_n = None

    return PredictResponse(
        probability=round(probability, 4),
        risk_label=risk_label(probability),
        peer_stats=PeerStats(
            industry_bucket=industry_bucket,
            country_bucket=country_bucket,
            peer_success_rate=peer_success_rate,
            peer_n=peer_n,
            overall_success_rate=float(metadata["overall_success_rate"]),
        ),
    )
