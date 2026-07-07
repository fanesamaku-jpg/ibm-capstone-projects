import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import folium
from streamlit_folium import st_folium

from analysis import (
    load_data, engineer_features, prepare_model_data, train_models,
    expected_value_analysis, overfitting_checklist, COST_NEW_BOOSTER, COST_REUSED_BOOSTER
)

st.set_page_config(page_title="SpaceX Falcon 9 Landing Prediction", page_icon="🚀", layout="wide")
st.title("🚀 SpaceX Falcon 9 First Stage Landing Prediction")
st.caption("IBM Data Science Professional Certificate capstone — rebuilt with an expected-value business framing")

st.info(
    "SpaceX advertises Falcon 9 launches at ~$62M; competitors without reusable boosters "
    "charge upward of $165M. Predicting whether the first stage will land isn't just a "
    "modeling exercise — it directly estimates what a launch actually costs."
)

df = load_data()
df = engineer_features(df)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total launches", len(df))
col2.metric("Successful landings", int(df["class"].sum()))
col3.metric("Historical success rate", f"{df['class'].mean()*100:.1f}%")
col4.metric("Launch sites", df["Launch Site"].nunique())

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Launch Site Map", "Exploratory Analysis", "Model Comparison",
    "Overfitting Checklist", "Expected Value Calculator"
])

with tab1:
    st.subheader("Where Falcon 9 launches happen — and how they turned out")
    m = folium.Map(location=[28.5, -80.6], zoom_start=3.5)
    for _, row in df.iterrows():
        color = "green" if row["class"] == 1 else "red"
        folium.CircleMarker(
            location=[row["Lat"], row["Long"]],
            radius=6, color=color, fill=True, fill_color=color, fill_opacity=0.7,
            popup=f"{row['Launch Site']} — {row['Date'].date()} — {'Success' if row['class']==1 else 'Failure'}"
        ).add_to(m)
    st_folium(m, width=1100, height=500)
    st.caption("Green = successful landing. Red = failed landing. Real coordinates, real outcomes.")

with tab2:
    st.subheader("Success rate by launch site")
    site_success = df.groupby("Launch Site")["class"].mean().sort_values(ascending=False) * 100
    st.bar_chart(site_success)

    st.subheader("Payload mass vs. landing outcome")
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = df["class"].map({1: "#3D9A6A", 0: "#D9622B"})
    ax.scatter(df["Payload Mass (kg)"], df["Flight Number"], c=colors, s=60)
    ax.set_xlabel("Payload Mass (kg)")
    ax.set_ylabel("Flight Number")
    ax.set_title("Payload Mass vs Flight Number (green=success, orange=failure)")
    st.pyplot(fig)

    st.subheader("Success rate over time")
    yearly = df.set_index("Date")["class"].resample("YE").mean() * 100
    st.line_chart(yearly)
    st.caption("SpaceX's landing success rate improved sharply as the program matured — visible directly in the real launch history.")

with tab3:
    st.subheader("Comparing four classification models")
    X, y = prepare_model_data(df)
    with st.spinner("Training models with grid search..."):
        results, X_test, y_test, scaler = train_models(X, y)

    comparison = pd.DataFrame({
        name: {"CV Accuracy": r["cv_accuracy"], "Test Accuracy": r["test_accuracy"], "F1 Score": r["f1"]}
        for name, r in results.items()
    }).T
    st.dataframe(comparison, use_container_width=True)

    best_model = max(results, key=lambda k: results[k]["test_accuracy"])
    st.success(f"Best performing model on held-out test data: **{best_model}** ({results[best_model]['test_accuracy']*100:.1f}% accuracy)")

    st.caption(f"Best parameters: {results[best_model]['best_params']}")

with tab4:
    st.subheader("📋 Data Science for Business checklist: Overfitting")
    st.write(
        "Per Provost & Fawcett's framework: a model that performs far better in cross-validation "
        "than on held-out test data has likely memorized patterns specific to the training folds, "
        "rather than learned something generalizable. This checklist flags that gap directly, "
        "so a strong CV score alone is never mistaken for a trustworthy model."
    )
    X, y = prepare_model_data(df)
    results, X_test, y_test, scaler = train_models(X, y)
    checklist_df = pd.DataFrame(overfitting_checklist(results))
    st.dataframe(checklist_df, use_container_width=True, hide_index=True)

with tab5:
    st.subheader("📋 Data Science for Business checklist: Expected Value Framework")
    st.write(
        "A landing prediction is only useful because of what it implies about cost. "
        "This calculator applies the expected value framework directly: "
        "**EV = P(land) × cost if it lands + P(no land) × cost if it doesn't.**"
    )

    prob = st.slider("Model-estimated landing probability", 0.0, 1.0, float(df["class"].mean()), 0.01)
    n_launches = st.slider("Number of future launches to project", 1, 50, 10)

    ev = expected_value_analysis(prob, n_launches)

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Expected cost per launch", f"${ev['expected_cost_per_launch']:,.0f}")
    col_b.metric("Naive competitor cost per launch", f"${ev['naive_competitor_cost_per_launch']:,.0f}")
    col_c.metric("Estimated savings per launch", f"${ev['estimated_savings_per_launch']:,.0f}")

    st.success(f"Projected savings across {n_launches} launches: **${ev['estimated_savings_n_launches']:,.0f}**")
    st.caption("This is the number that actually matters to a stakeholder — not the model's accuracy score in isolation.")
