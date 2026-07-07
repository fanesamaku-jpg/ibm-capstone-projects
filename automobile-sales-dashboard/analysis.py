"""
Historical Automobile Sales Dashboard — rebuilt from the IBM Data Visualization
with Python capstone. Real dataset (1980-2023, 528 records, XYZAutomotives).

Data Science for Business checklist applied: model evaluation only matters
in terms of the business decision it informs — here, the decision is when
to cut back or increase advertising/inventory ahead of a recession signal,
not just "what happened historically."
"""
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "historical_automobile_sales.csv"


def load_data():
    df = pd.read_csv(DATA_PATH)
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    df["Month"] = pd.Categorical(df["Month"], categories=month_order, ordered=True)
    return df


def yearly_stats(df, year=None):
    data = df if year is None else df[df["Year"] == year]
    return {
        "avg_sales_by_year": df.groupby("Year")["Automobile_Sales"].mean(),
        "monthly_sales": data.groupby("Month", observed=True)["Automobile_Sales"].mean(),
        "avg_sales_by_vehicle_type": data.groupby("Vehicle_Type")["Automobile_Sales"].mean().sort_values(ascending=False),
        "advertising_by_vehicle_type": data.groupby("Vehicle_Type")["Advertising_Expenditure"].sum().sort_values(ascending=False),
    }


def recession_stats(df):
    rec = df[df["Recession"] == 1]
    non_rec = df[df["Recession"] == 0]
    return {
        "avg_sales_recession": round(rec["Automobile_Sales"].mean(), 1),
        "avg_sales_normal": round(non_rec["Automobile_Sales"].mean(), 1),
        "sales_drop_pct": round((1 - rec["Automobile_Sales"].mean() / non_rec["Automobile_Sales"].mean()) * 100, 1),
        "sales_by_vehicle_type_recession": rec.groupby("Vehicle_Type")["Automobile_Sales"].mean().sort_values(),
        "advertising_recession": round(rec["Advertising_Expenditure"].mean(), 0),
        "advertising_normal": round(non_rec["Advertising_Expenditure"].mean(), 0),
        "unemployment_recession": round(rec["unemployment_rate"].mean(), 2),
        "unemployment_normal": round(non_rec["unemployment_rate"].mean(), 2),
    }


def advertising_roi_checklist(df):
    """
    Data Science for Business checklist — connecting spend to outcome, not
    just reporting both numbers separately. Computes a naive sales-per-
    advertising-dollar ratio during recession vs. normal periods, since
    the real business question is "does cutting ad spend in a recession
    actually protect margin, or does it just compound the sales drop?"
    """
    rec = df[df["Recession"] == 1]
    non_rec = df[df["Recession"] == 0]

    rec_ratio = rec["Automobile_Sales"].sum() / rec["Advertising_Expenditure"].sum()
    non_rec_ratio = non_rec["Automobile_Sales"].sum() / non_rec["Advertising_Expenditure"].sum()

    return {
        "sales_per_ad_dollar_recession": round(rec_ratio, 4),
        "sales_per_ad_dollar_normal": round(non_rec_ratio, 4),
        "interpretation": (
            "Higher ratio during recession suggests advertising works harder per dollar when "
            "competitors are also cutting spend — a case for maintaining, not slashing, ad "
            "budget in a downturn."
            if rec_ratio > non_rec_ratio else
            "Lower ratio during recession suggests advertising loses effectiveness when consumer "
            "demand itself has contracted — cutting spend may be defensible, but should be tested "
            "against the sales-drop percentage before deciding."
        )
    }
