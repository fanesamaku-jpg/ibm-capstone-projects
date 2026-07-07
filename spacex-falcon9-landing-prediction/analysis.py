"""
SpaceX Falcon 9 First Stage Landing Prediction
Rebuilt from the IBM Data Science Professional Certificate capstone,
with an explicit expected-value framing per "Data Science for Business"
(Provost & Fawcett): a landing prediction only matters because it maps
directly to a dollar figure — a reused first stage costs a fraction of
building a new one.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, jaccard_score, f1_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "spacex_launch_geo.csv"

# Business constants — from public SpaceX pricing (used in the original IBM capstone framing)
COST_NEW_BOOSTER = 165_000_000   # competitor cost per launch (no reuse)
COST_REUSED_BOOSTER = 62_000_000  # SpaceX advertised cost, enabled by reuse


def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def engineer_features(df):
    """Derive 'has this booster flown before' directly from real flight history —
    no synthetic data, just a genuine feature computed from the actual booster
    version column across all real launches in order."""
    df = df.sort_values("Date").reset_index(drop=True)
    seen_boosters = set()
    reused_flags = []
    flight_counts = []
    booster_flight_num = {}

    for _, row in df.iterrows():
        booster = row["Booster Version"]
        reused_flags.append(booster in seen_boosters)
        booster_flight_num[booster] = booster_flight_num.get(booster, 0) + 1
        flight_counts.append(booster_flight_num[booster])
        seen_boosters.add(booster)

    df["Reused"] = reused_flags
    df["Flights"] = flight_counts
    return df


def prepare_model_data(df):
    features = df[["Payload Mass (kg)", "Flights", "Reused", "Flight Number"]].copy()
    features["Reused"] = features["Reused"].astype(int)
    orbit_dummies = pd.get_dummies(df["Orbit"], prefix="Orbit")
    site_dummies = pd.get_dummies(df["Launch Site"], prefix="Site")
    X = pd.concat([features, orbit_dummies, site_dummies], axis=1)
    y = df["class"]
    return X, y


def train_models(X, y, test_size=0.2, random_state=2):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )

    models = {
        "Logistic Regression": GridSearchCV(
            LogisticRegression(max_iter=1000),
            {"C": [0.01, 0.1, 1, 10], "penalty": ["l2"]}, cv=5
        ),
        "SVM": GridSearchCV(
            SVC(), {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]}, cv=5
        ),
        "Decision Tree": GridSearchCV(
            DecisionTreeClassifier(random_state=random_state),
            {"max_depth": [2, 4, 6, 8], "criterion": ["gini", "entropy"]}, cv=5
        ),
        "KNN": GridSearchCV(
            KNeighborsClassifier(), {"n_neighbors": [3, 5, 7, 9]}, cv=5
        ),
    }

    results = {}
    for name, grid in models.items():
        grid.fit(X_train, y_train)
        preds = grid.predict(X_test)
        results[name] = {
            "best_params": grid.best_params_,
            "cv_accuracy": round(grid.best_score_, 3),
            "test_accuracy": round(accuracy_score(y_test, preds), 3),
            "f1": round(f1_score(y_test, preds, zero_division=0), 3),
            "jaccard": round(jaccard_score(y_test, preds, zero_division=0), 3),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
            "model": grid,
        }
    return results, X_test, y_test, scaler


def expected_value_analysis(landing_probability, n_future_launches=10):
    """
    Data Science for Business checklist — Expected Value Framework:

    EV(bid using our model) = P(land) x cost_if_land + P(no land) x cost_if_no_land

    A wrong "will land" prediction costs a company a much higher launch bid
    than it needed to make. A wrong "won't land" prediction means losing a
    bid to a competitor who correctly assumed reuse. The value of the model
    isn't its accuracy in isolation — it's the dollar difference this
    probability estimate creates in a real bidding decision.
    """
    p_land = landing_probability
    p_no_land = 1 - landing_probability

    expected_cost_per_launch = p_land * COST_REUSED_BOOSTER + p_no_land * COST_NEW_BOOSTER
    naive_cost_per_launch = COST_NEW_BOOSTER  # a competitor who always assumes no reuse

    savings_per_launch = naive_cost_per_launch - expected_cost_per_launch
    total_savings = savings_per_launch * n_future_launches

    return {
        "landing_probability": round(p_land, 3),
        "expected_cost_per_launch": round(expected_cost_per_launch, 0),
        "naive_competitor_cost_per_launch": naive_cost_per_launch,
        "estimated_savings_per_launch": round(savings_per_launch, 0),
        "estimated_savings_n_launches": round(total_savings, 0),
    }


def overfitting_checklist(results):
    """
    Data Science for Business checklist — Overfitting check:
    compares cross-validation accuracy (average across folds) against
    held-out test accuracy. A large gap between the two is the classic
    overfitting signal — the model memorized the training folds rather
    than learning a generalizable pattern.
    """
    checklist = []
    for name, r in results.items():
        gap = round(r["cv_accuracy"] - r["test_accuracy"], 3)
        flag = "⚠️ possible overfitting" if gap > 0.15 else "✓ gap within normal range"
        checklist.append({"model": name, "cv_accuracy": r["cv_accuracy"],
                           "test_accuracy": r["test_accuracy"], "gap": gap, "flag": flag})
    return checklist
