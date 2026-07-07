# Historical Automobile Sales Dashboard

**Rebuilt from the IBM Data Visualization with Python capstone**, using the real 1980-2023 sales history for the course's fictional company, XYZAutomotives — with a *Data Science for Business* checklist applied to connect the numbers to an actual spending decision, not just describe what happened historically.

## Data

Real dataset — 528 records spanning 1980-2023: monthly automobile sales, advertising expenditure, GDP, unemployment rate, consumer confidence, and recession flags across 5 vehicle categories (Supermini, Small Family, Medium Family, Executive, Sports) and multiple cities.

## Key finding

Recession periods show a **77% drop in average automobile sales** compared to normal periods, alongside unemployment roughly doubling. But advertising spend barely changes between the two — and the sales generated per advertising dollar drops to about a **quarter of its normal-period level** during a recession. That's the finding worth acting on, not just observing.

## What's different from the original coursework version

- **An advertising ROI checklist, not just a spend comparison.** The original assignment shows recession vs. non-recession statistics side by side. This version explicitly connects advertising spend to the sales it produced — the actual business question ("is this spend working") rather than two disconnected numbers.
- **Interactive, not static.** Both report modes (Yearly Statistics, Recession Period Statistics) run as a live Streamlit dashboard rather than fixed notebook output.
- **A direct business interpretation is generated alongside the numbers** — telling a stakeholder whether the data supports maintaining or cutting ad spend in a downturn, and why.

## Pipeline

```
data/
  historical_automobile_sales.csv   ← real XYZAutomotives dataset, 1980-2023
analysis.py                          ← data loading and business logic
app.py                                ← interactive Streamlit dashboard
```

## Run it yourself

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Stack

Python · pandas · matplotlib · Streamlit

## About

Rebuilt by Fanesa Maku from the IBM Data Science Professional Certificate, with business-framing concepts applied from *Data Science for Business* (Provost & Fawcett).

📱 +27 83 782 5454 · ✉️ fanesamaku@gmail.com
