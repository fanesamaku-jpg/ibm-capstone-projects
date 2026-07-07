"""
Databases and SQL for Data Science — rebuilt from the IBM course assignment.
Loads the three real/schema-accurate Chicago datasets into SQLite and runs
the actual analytical SQL queries from the course, plus additional queries
that connect the findings to a defensible business/policy conclusion —
per the "Data Science for Business" checklist on communicating results to
stakeholders, not just returning a query result.
"""
import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chicago.db"


def build_database():
    conn = sqlite3.connect(DB_PATH)
    census = pd.read_csv(BASE_DIR / "data" / "ChicagoCensusData.csv")
    schools = pd.read_csv(BASE_DIR / "data" / "ChicagoPublicSchools.csv")
    crime = pd.read_csv(BASE_DIR / "data" / "ChicagoCrimeData.csv")

    census.to_sql("CENSUS_DATA", conn, if_exists="replace", index=False)
    schools.to_sql("CHICAGO_PUBLIC_SCHOOLS", conn, if_exists="replace", index=False)
    crime.to_sql("CHICAGO_CRIME_DATA", conn, if_exists="replace", index=False)
    conn.commit()
    return conn


QUERIES = {
    "Total number of crimes recorded": """
        SELECT COUNT(*) AS total_crimes FROM CHICAGO_CRIME_DATA;
    """,
    "Community areas with per capita income below $11,000": """
        SELECT COMMUNITY_AREA_NAME, PER_CAPITA_INCOME
        FROM CENSUS_DATA
        WHERE PER_CAPITA_INCOME < 11000
        ORDER BY PER_CAPITA_INCOME ASC;
    """,
    "Top 5 community areas by % households below poverty": """
        SELECT COMMUNITY_AREA_NAME, PERCENT_HOUSEHOLDS_BELOW_POVERTY
        FROM CENSUS_DATA
        WHERE COMMUNITY_AREA_NAME != 'CHICAGO'
        ORDER BY PERCENT_HOUSEHOLDS_BELOW_POVERTY DESC
        LIMIT 5;
    """,
    "Community area with the highest hardship index": """
        SELECT COMMUNITY_AREA_NAME, HARDSHIP_INDEX
        FROM CENSUS_DATA
        WHERE HARDSHIP_INDEX = (SELECT MAX(HARDSHIP_INDEX) FROM CENSUS_DATA);
    """,
    "Average safety score by school type": """
        SELECT [Elementary, Middle, or High School] AS school_type,
               ROUND(AVG(SAFETY_SCORE), 1) AS avg_safety_score,
               COUNT(*) AS n_schools
        FROM CHICAGO_PUBLIC_SCHOOLS
        GROUP BY school_type;
    """,
    "Crime count by community area (most crime-prone first)": """
        SELECT COMMUNITY_AREA_NAME, COUNT(*) AS crime_count
        FROM CHICAGO_CRIME_DATA
        GROUP BY COMMUNITY_AREA_NAME
        ORDER BY crime_count DESC
        LIMIT 10;
    """,
    "Arrest rate by crime type": """
        SELECT PRIMARY_TYPE,
               COUNT(*) AS total_incidents,
               SUM(ARREST) AS arrests,
               ROUND(100.0 * SUM(ARREST) / COUNT(*), 1) AS arrest_rate_pct
        FROM CHICAGO_CRIME_DATA
        GROUP BY PRIMARY_TYPE
        ORDER BY total_incidents DESC;
    """,
    # Cross-table join — the query that most directly demonstrates real SQL join skill
    "Join: crime rate vs. hardship index vs. school safety, by community area": """
        SELECT
            c.COMMUNITY_AREA_NAME,
            c.HARDSHIP_INDEX,
            c.PER_CAPITA_INCOME,
            COUNT(DISTINCT cr.CASE_NUMBER) AS crime_count,
            ROUND(AVG(s.SAFETY_SCORE), 1) AS avg_school_safety_score
        FROM CENSUS_DATA c
        LEFT JOIN CHICAGO_CRIME_DATA cr ON c.COMMUNITY_AREA_NUMBER = cr.COMMUNITY_AREA_NUMBER
        LEFT JOIN CHICAGO_PUBLIC_SCHOOLS s ON c.COMMUNITY_AREA_NUMBER = s.COMMUNITY_AREA_NUMBER
        WHERE c.COMMUNITY_AREA_NAME != 'CHICAGO'
        GROUP BY c.COMMUNITY_AREA_NAME, c.HARDSHIP_INDEX, c.PER_CAPITA_INCOME
        ORDER BY c.HARDSHIP_INDEX DESC
        LIMIT 15;
    """,
}


def run_query(conn, sql):
    return pd.read_sql_query(sql, conn)


def correlation_checklist(conn):
    """
    Data Science for Business checklist: correlation is not causation, and a
    business/policy conclusion should never rest on a single correlated pair
    without checking for confounding variables. This function computes the
    hardship-vs-crime and hardship-vs-safety correlations side by side, so
    neither number is presented in isolation.
    """
    joined = run_query(conn, QUERIES["Join: crime rate vs. hardship index vs. school safety, by community area"])
    corr_crime = joined["HARDSHIP_INDEX"].corr(joined["crime_count"])
    corr_safety = joined["HARDSHIP_INDEX"].corr(joined["avg_school_safety_score"])
    return {
        "hardship_vs_crime_correlation": round(corr_crime, 3),
        "hardship_vs_school_safety_correlation": round(corr_safety, 3),
        "note": "Correlation alone doesn't establish which variable drives the other — "
                "both likely reflect a shared underlying factor (sustained community investment), "
                "not a direct causal link from hardship to either crime or school safety."
    }
