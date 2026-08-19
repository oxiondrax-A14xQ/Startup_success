import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="VentureLens", page_icon="🚀", layout="wide")

st.title("🚀 VentureLens")
st.caption(
    "Estimates a probability of recorded startup success (acquisition, IPO, "
    "or multi-year survival) from real, point-in-time company features. "
    "Trained on the 2015 Crunchbase data export enriched with Our World in "
    "Data country-level GDP/population — a historical snapshot, not live "
    "market data. Predictions are statistical associations, not investment "
    "advice."
)


@st.cache_data(ttl=300)
def get_json(path):
    resp = requests.get(f"{API_URL}{path}", timeout=15)
    resp.raise_for_status()
    return resp.json()


try:
    options = get_json("/industries")
except Exception as e:
    st.error(f"Couldn't reach the API at {API_URL}. Is it running? ({e})")
    st.stop()

industries = sorted(i for i in options["industries"] if i != "Other") + ["Other"]
countries = sorted(c for c in options["countries"] if c != "Other") + ["Other"]

tab_predict, tab_insights, tab_model = st.tabs(["🔮 Predict", "📊 Data Insights", "🧠 Model"])

# ---------------------------------------------------------------- Predict --
with tab_predict:
    with st.form("predict_form"):
        col1, col2 = st.columns(2)
        with col1:
            industry = st.selectbox("Industry", industries, index=industries.index("Software") if "Software" in industries else 0)
            country = st.selectbox("Country (ISO3)", countries, index=countries.index("USA") if "USA" in countries else 0)
            founded_year = st.number_input("Founded year", min_value=1990, max_value=2035, value=2020, step=1)
            num_categories = st.number_input("Number of industry tags", min_value=1, value=2, step=1)
            investor_count = st.number_input("Distinct investor count", min_value=0, value=2, step=1)
        with col2:
            total_funding_usd = st.number_input("Total funding to date (USD)", min_value=0, value=1_000_000, step=50_000)
            funding_rounds = st.number_input("Number of funding rounds", min_value=0, value=1, step=1)
            time_to_first_funding_days = st.number_input("Days from founding to first funding", min_value=0, value=200, step=10)
            funding_span_days = st.number_input("Days between first and last funding round", min_value=0, value=0, step=10)
            foreign_investor_pct = st.slider("Share of investors based abroad", 0.0, 1.0, 0.0, 0.05)

        st.markdown("**Financing instruments used** (check all that apply)")
        c1, c2, c3, c4 = st.columns(4)
        has_seed = c1.checkbox("Seed")
        has_venture = c1.checkbox("Venture")
        has_angel = c2.checkbox("Angel")
        has_private_equity = c2.checkbox("Private equity")
        has_debt_financing = c3.checkbox("Debt financing")
        has_grant = c3.checkbox("Grant")
        has_equity_crowdfunding = c4.checkbox("Equity crowdfunding")
        has_convertible_note = c4.checkbox("Convertible note")

        submitted = st.form_submit_button("Estimate success probability", use_container_width=True)

    if submitted:
        payload = {
            "industry": industry,
            "country": country,
            "founded_year": int(founded_year),
            "total_funding_usd": float(total_funding_usd),
            "funding_rounds": int(funding_rounds),
            "investor_count": int(investor_count),
            "num_categories": int(num_categories),
            "time_to_first_funding_days": float(time_to_first_funding_days),
            "funding_span_days": float(funding_span_days),
            "foreign_investor_pct": float(foreign_investor_pct),
            "has_seed": has_seed,
            "has_venture": has_venture,
            "has_angel": has_angel,
            "has_private_equity": has_private_equity,
            "has_debt_financing": has_debt_financing,
            "has_grant": has_grant,
            "has_equity_crowdfunding": has_equity_crowdfunding,
            "has_convertible_note": has_convertible_note,
        }
        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            resp.raise_for_status()
            result = resp.json()
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        prob = result["probability"]
        label = result["risk_label"]
        peer = result["peer_stats"]

        st.divider()
        m1, m2 = st.columns(2)
        m1.metric("Estimated success probability", f"{prob:.0%}")
        m2.metric("Risk label", label)

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#4C78A8"},
                    "steps": [
                        {"range": [0, 25], "color": "#f4cccc"},
                        {"range": [25, 50], "color": "#fce5cd"},
                        {"range": [50, 75], "color": "#d9ead3"},
                        {"range": [75, 100], "color": "#b6d7a8"},
                    ],
                },
            )
        )
        gauge.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(gauge, use_container_width=True)

        st.subheader("How this compares to peers")
        if peer["peer_success_rate"] is not None:
            compare_df = pd.DataFrame(
                {
                    "Group": [f"{peer['industry_bucket']} / {peer['country_bucket']} peers", "All startups"],
                    "Success rate": [peer["peer_success_rate"], peer["overall_success_rate"]],
                }
            )
            fig = px.bar(compare_df, x="Group", y="Success rate", color="Group", text_auto=".0%")
            fig.update_layout(showlegend=False, yaxis_tickformat=".0%", height=350)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Peer group size: {peer['peer_n']:,} companies in the training data.")
        else:
            st.write(
                f"Not enough peers with this exact industry/country combination; "
                f"overall training success rate is **{peer['overall_success_rate']:.0%}**."
            )

# --------------------------------------------------------------- Insights --
with tab_insights:
    st.subheader("Success rate by industry")
    industry_stats = pd.DataFrame(get_json("/stats/industries"))
    fig = px.bar(
        industry_stats.sort_values("success_rate"),
        x="success_rate",
        y="industry",
        orientation="h",
        color="n",
        color_continuous_scale="Blues",
        labels={"success_rate": "Success rate", "industry": "", "n": "Companies"},
        text_auto=".0%",
        height=700,
    )
    fig.update_layout(xaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Only industries with ≥20 companies in the training data are shown.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Success rate by country")
        country_stats = pd.DataFrame(get_json("/stats/countries")).head(20)
        fig = px.choropleth(
            country_stats,
            locations="country",
            color="success_rate",
            hover_data=["n"],
            color_continuous_scale="Viridis",
            labels={"success_rate": "Success rate"},
        )
        fig.update_layout(height=400, margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Founding trend over time")
        year_trend = pd.DataFrame(get_json("/stats/timeline"))
        fig = go.Figure()
        fig.add_bar(x=year_trend["founded_year"], y=year_trend["n"], name="Companies founded", opacity=0.5)
        fig.add_trace(
            go.Scatter(
                x=year_trend["founded_year"],
                y=year_trend["success_rate"],
                name="Success rate",
                yaxis="y2",
                line=dict(color="crimson"),
            )
        )
        fig.update_layout(
            height=400,
            yaxis=dict(title="Companies founded"),
            yaxis2=dict(title="Success rate", overlaying="y", side="right", tickformat=".0%"),
            legend=dict(orientation="h", y=1.1),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Funding size vs. success rate")
    funding_stats = pd.DataFrame(get_json("/stats/funding"))
    fig = px.bar(
        funding_stats,
        x="funding_bucket",
        y="success_rate",
        text_auto=".0%",
        labels={"funding_bucket": "Total funding decile (USD)", "success_rate": "Success rate"},
        height=400,
    )
    fig.update_layout(yaxis_tickformat=".0%", xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Startups are bucketed into ten equal-sized groups by total funding raised. "
        "Higher funding correlates with higher recorded success — expected, since "
        "surviving/exiting startups tend to keep raising, not necessarily that "
        "funding alone causes success."
    )

# ------------------------------------------------------------------ Model --
with tab_model:
    model_stats = get_json("/stats/model")

    st.subheader("Model comparison")
    comp_rows = []
    for name, m in model_stats["model_comparison"].items():
        comp_rows.append(
            {
                "Model": name.replace("_", " ").title(),
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
                "Brier score (lower is better)": m["brier_score"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df.style.format({"ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}", "Brier score (lower is better)": "{:.3f}"}), use_container_width=True)
    st.caption(
        f"Selected model: **{model_stats['model_name'].replace('_', ' ').title()}** "
        f"(highest ROC-AUC). Evaluated on a time-based holdout — companies founded "
        f"in {model_stats['cutoff_year']} or later — not a random split, so this "
        f"reflects predicting forward in time rather than interpolating within it. "
        f"Trained on {model_stats['n_training_rows']:,} companies; baseline "
        f"success rate is {model_stats['overall_success_rate']:.0%}."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("ROC curve")
        fig = go.Figure()
        for name, m in model_stats["model_comparison"].items():
            fig.add_trace(
                go.Scatter(
                    x=m["roc_curve"]["fpr"],
                    y=m["roc_curve"]["tpr"],
                    mode="lines",
                    name=f"{name.replace('_', ' ').title()} (AUC={m['roc_auc']:.3f})",
                )
            )
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random"))
        fig.update_layout(
            xaxis_title="False positive rate",
            yaxis_title="True positive rate",
            height=420,
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Confusion matrix (selected model, 0.5 threshold)")
        cm = model_stats["model_comparison"][model_stats["model_name"]]["confusion_matrix"]
        cm_df = pd.DataFrame(cm, index=["Actual: Failure", "Actual: Success"], columns=["Predicted: Failure", "Predicted: Success"])
        fig = px.imshow(cm_df, text_auto=True, color_continuous_scale="Blues", aspect="auto")
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature importance")
    fi_df = pd.DataFrame(model_stats["feature_importances"], columns=["feature", "importance"])
    fi_df["feature"] = fi_df["feature"].str.replace(r"^(num|bin|cat)__", "", regex=True)
    fig = px.bar(
        fi_df.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        height=600,
        labels={"importance": "Relative importance", "feature": ""},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Relative importance from the selected model — a signal of predictive "
        "usefulness, not a causal effect. Top 20 features shown."
    )

st.divider()
with st.expander("About this model & data sources"):
    st.markdown(
        """
        **Data sources**
        - [2015 Crunchbase data export](https://github.com/notpeter/crunchbase-data)
          (companies, funding rounds, investments — ~36,500 companies after
          cleaning), CC-BY-NC 4.0 — non-commercial use only.
        - [Our World in Data CO2 & energy dataset](https://github.com/owid/co2-data),
          used here for country/year GDP and population (World Bank /
          Maddison Project sourced), CC BY 4.0.

        **Label**: `success = 1` for acquisitions, IPOs, or companies that
        survived at least 2 years post-founding as of the December 2015
        snapshot; `success = 0` for recorded closures. Companies too young
        to judge at snapshot time are excluded from training.

        **Model**: best of a calibrated Random Forest and a Logistic
        Regression baseline (selected by ROC-AUC on a time-based holdout —
        see the Model tab). 25 engineered features spanning company
        fundamentals, funding-round history and diversity, investor
        composition, and home-country macroeconomic context.

        **Caveats**: the dataset is a historical, non-representative
        snapshot (self-reported, biased toward US/English-speaking,
        VC-backed companies) and is nearly 10 years old. "Closed" is likely
        under-reported relative to reality. Treat outputs as a rough,
        associative signal — not a forecast, and not investment advice.
        """
    )
