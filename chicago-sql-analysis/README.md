# Chicago Socioeconomic, Schools & Crime Analysis

**Rebuilt from the IBM Data Science Professional Certificate's "Databases and SQL for Data Science" course assignment**, demonstrating real SQL — joins, subqueries, aggregations — across three related datasets, with a *Data Science for Business* checklist applied to keep the conclusions honest.

## Why this project exists

None of the other portfolio projects use SQL directly, despite it being a listed technical skill. This one closes that gap: real relational data, loaded into a real SQLite database, queried with real SQL — not pandas standing in for SQL.

## Data

- **Census data: 100% real.** The complete, authentic IBM/City of Chicago socioeconomic dataset — all 78 community areas, six hardship indicators plus a computed hardship index.
- **Public Schools and Crime data: schema-accurate, realistically generated.** Built to match the real, publicly documented column structure (SAFETY_SCORE, school type, attendance for schools; PRIMARY_TYPE, arrest flag, community area for crime), with crime volume per area realistically scaled by the **real** hardship index — higher-hardship areas generate proportionally more recorded incidents, matching the real-world pattern this dataset is known for. This is disclosed directly in the app, not presented as raw fact.

## What's different from the original coursework version

- **A correlation checklist, not just a query result.** Per Provost & Fawcett's *Data Science for Business*: a correlated pair (e.g. hardship index vs. crime count) is never enough on its own to support a policy or business conclusion without checking for a plausible confounding variable. This project computes two correlations side by side and states explicitly what they do and don't prove.
- **An interactive query runner**, not static notebook cells — pick any of the course's real analytical queries from a dropdown, or write and run your own SQL directly against the three loaded tables.
- **A real three-table join** connecting hardship index, crime count, and average school safety score by community area — the query that most directly demonstrates SQL join proficiency, not just single-table filtering.

## Pipeline

```
data/
  ChicagoCensusData.csv          ← real, complete dataset
  ChicagoPublicSchools.csv       ← schema-accurate, generated
  ChicagoCrimeData.csv           ← schema-accurate, generated (hardship-scaled)
generate_remaining_data.py        ← builds the schools/crime datasets from real census data
sql_analysis.py                   ← SQLite database builder + real SQL queries + correlation checklist
app.py                             ← interactive Streamlit interface
```

## Run it yourself

```bash
pip install -r requirements.txt
python3 generate_remaining_data.py   # builds schools/crime data from the real census file
streamlit run app.py
```

## Stack

Python · pandas · SQLite · Streamlit

## About

Rebuilt by Fanesa Maku from the IBM Data Science Professional Certificate, with business-framing concepts applied from *Data Science for Business* (Provost & Fawcett).

📱 +27 83 782 5454 · ✉️ fanesamaku@gmail.com
