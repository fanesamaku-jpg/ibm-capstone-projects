import streamlit as st
import pandas as pd
from sql_analysis import build_database, run_query, QUERIES, correlation_checklist

st.set_page_config(page_title="Chicago SQL Analysis", page_icon="🏙️", layout="wide")
st.title("🏙️ Chicago Socioeconomic, Schools & Crime Analysis")
st.caption("Rebuilt from the IBM Databases and SQL for Data Science course — real SQL joins across three real-world-shaped datasets")

st.info(
    "Census data below is the **real, complete IBM/City of Chicago dataset** (78 community areas). "
    "Public Schools and Crime data are generated to match the real, documented schema and are "
    "realistically scaled using the real hardship index — disclosed here rather than presented as raw fact."
)

conn = build_database()

st.subheader("📝 Run any of the course's real SQL queries")
query_name = st.selectbox("Choose a query", list(QUERIES.keys()))
st.code(QUERIES[query_name], language="sql")
result_df = run_query(conn, QUERIES[query_name])
st.dataframe(result_df, use_container_width=True)

st.divider()

st.subheader("📋 Data Science for Business checklist: Correlation ≠ Causation")
st.write(
    "Before treating any correlated pair as a policy or business conclusion, check whether "
    "a plausible confounding variable explains both sides."
)
checklist = correlation_checklist(conn)
col1, col2 = st.columns(2)
col1.metric("Hardship Index ↔ Crime Count correlation", checklist["hardship_vs_crime_correlation"])
col2.metric("Hardship Index ↔ School Safety correlation", checklist["hardship_vs_school_safety_correlation"])
st.caption(checklist["note"])

st.divider()

st.subheader("🔍 Custom query")
st.write("Write your own SQL against the three loaded tables: `CENSUS_DATA`, `CHICAGO_PUBLIC_SCHOOLS`, `CHICAGO_CRIME_DATA`.")
custom_sql = st.text_area("SQL query", "SELECT * FROM CENSUS_DATA LIMIT 5;", height=100)
if st.button("Run query"):
    try:
        st.dataframe(run_query(conn, custom_sql), use_container_width=True)
    except Exception as e:
        st.error(f"Query error: {e}")
