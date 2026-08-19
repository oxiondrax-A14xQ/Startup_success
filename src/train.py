"""
Train the VentureLens startup-success model on data/startups.csv (25
real, engineered features -- see src/data_prep.py for provenance).

Compares two model families on a time-based holdout (Random Forest vs.
Logistic Regression) and keeps whichever has the better ROC-AUC, so the
"best" model claim is measured, not assumed.

Saves:
  models/model.joblib     -- fitted sklearn Pipeline (winning model)
  models/metadata.joblib  -- feature lists, peer stats, eval metrics for
                              both candidate models, feature importances,
                              ROC-curve points, and other data the API/
                              dashboard use to render charts.
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "founded_year",
    "funding_total_usd",
    "funding_rounds",
    "avg_round_size_usd",
    "time_to_first_funding_days",
    "funding_span_days",
    "num_round_types",
    "num_categories",
    "investor_count",
    "foreign_investor_pct",
    "gdp_per_capita_usd",
    "population",
]
BINARY_FEATURES = [
    "has_seed",
    "has_venture",
    "has_angel",
    "has_private_equity",
    "has_debt_financing",
    "has_grant",
    "has_equity_crowdfunding",
    "has_convertible_note",
]
CATEGORICAL_FEATURES = ["industry", "country"]
TARGET = "success"

TOP_N_INDUSTRIES = 30
TOP_N_COUNTRIES = 25
TEST_FRACTION = 0.2


def bucket_rare_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    top_industries = df["industry"].value_counts().nlargest(TOP_N_INDUSTRIES).index
    top_countries = df["country"].value_counts().nlargest(TOP_N_COUNTRIES).index
    df["industry"] = df["industry"].where(df["industry"].isin(top_industries), "Other")
    df["country"] = df["country"].where(df["country"].isin(top_countries), "Other")
    return df


def time_based_split(df: pd.DataFrame):
    df_sorted = df.sort_values("founded_year")
    cutoff_idx = int(len(df_sorted) * (1 - TEST_FRACTION))
    cutoff_year = df_sorted.iloc[cutoff_idx]["founded_year"]
    train = df_sorted[df_sorted["founded_year"] < cutoff_year]
    test = df_sorted[df_sorted["founded_year"] >= cutoff_year]
    return train, test, int(cutoff_year)


def build_preprocessor() -> ColumnTransformer:
    numeric_transform = Pipeline(
        steps=[("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    binary_transform = SimpleImputer(strategy="constant", fill_value=0)
    categorical_transform = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transform, NUMERIC_FEATURES),
            ("bin", binary_transform, BINARY_FEATURES),
            ("cat", categorical_transform, CATEGORICAL_FEATURES),
        ]
    )


def evaluate(pipeline, X_test, y_test) -> dict:
    proba = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    # Downsample ROC curve points for compact storage/plotting.
    idx = np.linspace(0, len(fpr) - 1, min(200, len(fpr))).astype(int)
    cm = confusion_matrix(y_test, (proba >= 0.5).astype(int)).tolist()
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "brier_score": float(brier_score_loss(y_test, proba)),
        "roc_curve": {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()},
        "confusion_matrix": cm,  # [[TN, FP], [FN, TP]] at 0.5 threshold
    }


def main():
    df = pd.read_csv("data/startups.csv")
    df = bucket_rare_categories(df)

    train_df, test_df, cutoff_year = time_based_split(df)
    print(f"Time-based split at founded_year >= {cutoff_year}")
    print(f"Train: {len(train_df):,} rows | Test: {len(test_df):,} rows")

    features = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
    X_train, y_train = train_df[features], train_df[TARGET]
    X_test, y_test = test_df[features], test_df[TARGET]

    candidates = {}

    # --- Candidate 1: calibrated Random Forest ---
    preprocess_rf = build_preprocessor()
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1
    )
    rf_pipeline = Pipeline(
        steps=[("preprocess", preprocess_rf), ("clf", CalibratedClassifierCV(rf, method="isotonic", cv=5))]
    )
    rf_pipeline.fit(X_train, y_train)
    candidates["random_forest"] = {
        "pipeline": rf_pipeline,
        "metrics": evaluate(rf_pipeline, X_test, y_test),
    }

    # --- Candidate 2: Logistic Regression (interpretable baseline) ---
    preprocess_lr = build_preprocessor()
    lr = LogisticRegression(max_iter=2000)
    lr_pipeline = Pipeline(steps=[("preprocess", preprocess_lr), ("clf", lr)])
    lr_pipeline.fit(X_train, y_train)
    candidates["logistic_regression"] = {
        "pipeline": lr_pipeline,
        "metrics": evaluate(lr_pipeline, X_test, y_test),
    }

    for name, c in candidates.items():
        m = c["metrics"]
        print(f"{name}: ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  Brier={m['brier_score']:.4f}")

    winner_name = max(candidates, key=lambda k: candidates[k]["metrics"]["roc_auc"])
    winner = candidates[winner_name]
    print(f"Selected model: {winner_name}")

    # Feature importances for the chart in the dashboard. For the RF this
    # is native impurity-based importance (via the underlying uncalibrated
    # estimator averaged across the CV folds' base estimators); for LR it's
    # the absolute standardized coefficient. Both are approximate signals
    # of relative feature influence, not causal effect sizes.
    feature_names = list(
        winner["pipeline"].named_steps["preprocess"].get_feature_names_out()
    )
    clf = winner["pipeline"].named_steps["clf"]
    if winner_name == "random_forest":
        importances = np.mean(
            [est.feature_importances_ for est in clf.calibrated_classifiers_[0].estimator.estimators_]
            if hasattr(clf.calibrated_classifiers_[0], "estimator")
            else [c.estimator.feature_importances_ for c in clf.calibrated_classifiers_],
            axis=0,
        )
    else:
        importances = np.abs(clf.coef_[0])
    importances = importances / importances.sum()
    top_features = sorted(zip(feature_names, importances.tolist()), key=lambda x: -x[1])[:20]

    # Peer stats + a few aggregate tables the dashboard renders directly
    # (industry success rates, funding-year trend, geography), computed on
    # the full cleaned dataset since they're descriptive, not predictive.
    peer_stats = (
        df.groupby(["industry", "country"])[TARGET]
        .agg(["mean", "count"])
        .rename(columns={"mean": "success_rate", "count": "n"})
        .reset_index()
    )
    peer_stats = peer_stats[peer_stats["n"] >= 5]

    industry_stats = (
        df.groupby("industry")[TARGET]
        .agg(["mean", "count"])
        .rename(columns={"mean": "success_rate", "count": "n"})
        .query("n >= 20")
        .sort_values("success_rate", ascending=False)
        .reset_index()
        .to_dict(orient="records")
    )
    country_stats = (
        df.groupby("country")[TARGET]
        .agg(["mean", "count"])
        .rename(columns={"mean": "success_rate", "count": "n"})
        .query("n >= 20")
        .sort_values("n", ascending=False)
        .reset_index()
        .to_dict(orient="records")
    )
    year_trend = (
        df.groupby("founded_year")
        .agg(n=(TARGET, "size"), success_rate=(TARGET, "mean"), median_funding=("funding_total_usd", "median"))
        .reset_index()
        .to_dict(orient="records")
    )
    funding_vs_success = (
        df.assign(funding_bucket=pd.qcut(df["funding_total_usd"], 10, duplicates="drop"))
        .groupby("funding_bucket", observed=True)[TARGET]
        .agg(["mean", "count"])
        .rename(columns={"mean": "success_rate", "count": "n"})
        .reset_index()
    )
    funding_vs_success["funding_bucket"] = funding_vs_success["funding_bucket"].astype(str)
    funding_vs_success = funding_vs_success.to_dict(orient="records")

    metadata = {
        "numeric_features": NUMERIC_FEATURES,
        "binary_features": BINARY_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "valid_industries": sorted(df["industry"].unique().tolist()),
        "valid_countries": sorted(df["country"].unique().tolist()),
        "overall_success_rate": float(df[TARGET].mean()),
        "peer_stats": peer_stats.to_dict(orient="records"),
        "industry_stats": industry_stats,
        "country_stats": country_stats,
        "year_trend": year_trend,
        "funding_vs_success": funding_vs_success,
        "model_name": winner_name,
        "model_comparison": {k: v["metrics"] for k, v in candidates.items()},
        "feature_importances": top_features,
        "n_training_rows": len(df),
        "cutoff_year": cutoff_year,
    }

    joblib.dump(winner["pipeline"], "models/model.joblib")
    joblib.dump(metadata, "models/metadata.joblib")
    print("Saved models/model.joblib and models/metadata.joblib")


if __name__ == "__main__":
    main()
