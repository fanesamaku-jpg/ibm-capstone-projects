# SpaceX Falcon 9 First Stage Landing Prediction

**Rebuilt from the IBM Data Science Professional Certificate capstone**, with an explicit business framing drawn from *Data Science for Business* (Provost & Fawcett): a landing prediction is only useful because of what it implies about cost, not for its accuracy score in isolation.

## The business question

SpaceX advertises Falcon 9 launches at ~$62M. Competitors without a reusable first stage charge upward of $165M. The gap exists because SpaceX can recover and reuse the booster — so predicting whether a landing will succeed is really a way of predicting a launch's true cost. This project builds that prediction, then explicitly converts it into a dollar figure a stakeholder would actually act on.

## Data

Real SpaceX launch history — 56 launches across 4 launch sites (CCAFS LC-40, CCAFS SLC-40, KSC LC-39A, VAFB SLC-4E), including payload mass, orbit, mission/landing outcome, and launch site coordinates. No synthetic data — the "Reused" and "Flights" features are engineered directly from the real booster version history (checking whether each booster serial number appears in an earlier real launch), not estimated or simulated.

## What's different from the original coursework version

- **Expected value framework applied directly to the prediction.** The original capstone stops at model accuracy. This version adds an interactive calculator that converts a landing probability into projected cost savings across a chosen number of future launches — the actual business-facing output a stakeholder would want.
- **An explicit overfitting checklist.** Every model's cross-validation accuracy is compared against its held-out test accuracy, with a flag raised if the gap suggests the model memorized training folds rather than learned a generalizable pattern.
- **Interactive, not notebook-only.** The full pipeline — geospatial map, EDA, model comparison, overfitting check, and expected value calculator — runs as a single Streamlit app, not a series of static notebook cells.

## Pipeline

```
data/
  spacex_launch_geo.csv     ← real SpaceX launch data with coordinates
analysis.py                  ← data loading, feature engineering, modeling, business logic
app.py                       ← interactive Streamlit interface
```

1. **Load & engineer features** — payload mass, orbit, launch site, and a genuinely-derived "has this booster flown before" flag from real flight history.
2. **Train four classifiers** — Logistic Regression, SVM, Decision Tree, KNN — each tuned via grid search cross-validation.
3. **Overfitting checklist** — CV accuracy vs. test accuracy gap, flagged per model.
4. **Expected value calculator** — converts any landing probability into a projected dollar savings figure across a chosen number of future launches.
5. **Geospatial map** — real launch site coordinates, colored by real outcome.

## Run it yourself

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Stack

Python · pandas · scikit-learn · folium · streamlit-folium · matplotlib

## About

Rebuilt by Fanesa Maku from the IBM Data Science Professional Certificate capstone, with business-framing concepts applied from *Data Science for Business* (Provost & Fawcett).

📱 +27 83 782 5454 · ✉️ fanesamaku@gmail.com
