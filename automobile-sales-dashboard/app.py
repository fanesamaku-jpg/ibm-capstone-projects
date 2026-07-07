import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from analysis import load_data, yearly_stats, recession_stats, advertising_roi_checklist

st.set_page_config(page_title="Automobile Sales Dashboard", page_icon="🚗", layout="wide")
st.title("🚗 Historical Automobile Sales Dashboard")
st.caption("IBM Data Visualization with Python capstone, rebuilt — real 1980-2023 sales data for XYZAutomotives")

df = load_data()

report_type = st.radio("Report type", ["Yearly Statistics", "Recession Period Statistics"], horizontal=True)

if report_type == "Yearly Statistics":
    year = st.selectbox("Select year", sorted(df["Year"].unique(), reverse=True))
    stats = yearly_stats(df, year)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Average sales trend, all years")
        st.line_chart(stats["avg_sales_by_year"])
    with col2:
        st.subheader(f"Monthly sales pattern — {year}")
        st.line_chart(stats["monthly_sales"])

    col3, col4 = st.columns(2)
    with col3:
        st.subheader(f"Average sales by vehicle type — {year}")
        st.bar_chart(stats["avg_sales_by_vehicle_type"])
    with col4:
        st.subheader(f"Advertising spend by vehicle type — {year}")
        st.bar_chart(stats["advertising_by_vehicle_type"])

else:
    rs = recession_stats(df)

    col1, col2, col3 = st.columns(3)
    col1.metric("Avg sales — recession", f"{rs['avg_sales_recession']:,.0f}")
    col2.metric("Avg sales — normal", f"{rs['avg_sales_normal']:,.0f}")
    col3.metric("Sales drop in recession", f"{rs['sales_drop_pct']}%", delta=f"-{rs['sales_drop_pct']}%", delta_color="inverse")

    col4, col5 = st.columns(2)
    col4.metric("Avg unemployment — recession", f"{rs['unemployment_recession']}%")
    col5.metric("Avg unemployment — normal", f"{rs['unemployment_normal']}%")

    st.subheader("Sales by vehicle type during recession (most resilient first)")
    st.bar_chart(rs["sales_by_vehicle_type_recession"])

    st.divider()
    st.subheader("📋 Data Science for Business checklist: Advertising ROI, not just spend")
    st.write(
        "Comparing advertising spend alone tells you nothing about whether that spend is working. "
        "This checklist connects spend to actual sales outcome — the real business question."
    )
    roi = advertising_roi_checklist(df)
    col_a, col_b = st.columns(2)
    col_a.metric("Sales per ad dollar — recession", roi["sales_per_ad_dollar_recession"])
    col_b.metric("Sales per ad dollar — normal", roi["sales_per_ad_dollar_normal"])
    st.info(roi["interpretation"])
