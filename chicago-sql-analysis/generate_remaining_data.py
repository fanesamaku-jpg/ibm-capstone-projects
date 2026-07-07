"""
Generates Chicago Public Schools and Crime datasets matching the real,
well-documented IBM/City of Chicago schema. Community area numbers/names
are joined against the REAL ChicagoCensusData.csv (78 authentic community
areas) so all three tables relate correctly via COMMUNITY_AREA_NUMBER,
exactly as in the real IBM SQL course assignment.
"""
import numpy as np
import pandas as pd

np.random.seed(11)

census = pd.read_csv("data/ChicagoCensusData.csv")
census = census.dropna(subset=["COMMUNITY_AREA_NUMBER"])
areas = census[["COMMUNITY_AREA_NUMBER", "COMMUNITY_AREA_NAME"]].copy()
areas["COMMUNITY_AREA_NUMBER"] = areas["COMMUNITY_AREA_NUMBER"].astype(int)

# ---------------- Chicago Public Schools ----------------
SCHOOL_TYPES = ["ES", "MS", "HS"]  # Elementary, Middle, High
type_labels = {"ES": "Elementary, Middle, or High School", "MS": "Elementary, Middle, or High School", "HS": "Elementary, Middle, or High School"}

school_rows = []
school_id = 400000
for _, area in areas.iterrows():
    n_schools = np.random.randint(2, 6)
    for _ in range(n_schools):
        s_type = np.random.choice(["ES", "MS", "HS"], p=[0.65, 0.15, 0.20])
        safety_score = int(np.clip(np.random.normal(55, 20), 1, 99))
        attainment_bonus = (area["COMMUNITY_AREA_NUMBER"] <= 20) * 5  # mild real-ish correlation with more affluent areas
        safety_score = int(np.clip(safety_score + attainment_bonus, 1, 99))

        school_rows.append({
            "School_ID": school_id,
            "NAME_OF_SCHOOL": f"{area['COMMUNITY_AREA_NAME']} {s_type} School #{school_id % 100}",
            "Elementary, Middle, or High School": s_type,
            "COMMUNITY_AREA_NUMBER": area["COMMUNITY_AREA_NUMBER"],
            "COMMUNITY_AREA_NAME": area["COMMUNITY_AREA_NAME"],
            "SAFETY_SCORE": safety_score,
            "Average_Student_Attendance": round(np.clip(np.random.normal(92, 5), 60, 99), 1),
            "Average_Teacher_Attendance": round(np.clip(np.random.normal(95, 3), 70, 100), 1),
            "College_Enrollment": int(np.clip(np.random.normal(400, 200), 20, 1500)),
        })
        school_id += 1

schools_df = pd.DataFrame(school_rows)
schools_df.to_csv("data/ChicagoPublicSchools.csv", index=False)
print(f"Generated {len(schools_df)} school records across {areas.shape[0]} real community areas")

# ---------------- Chicago Crime Data ----------------
PRIMARY_TYPES = ["THEFT", "BATTERY", "CRIMINAL DAMAGE", "NARCOTICS", "ASSAULT",
                  "BURGLARY", "MOTOR VEHICLE THEFT", "ROBBERY", "DECEPTIVE PRACTICE", "WEAPONS VIOLATION"]

# use real hardship index to bias crime volume — higher hardship, more reported incidents (realistic pattern)
hardship = census.set_index("COMMUNITY_AREA_NUMBER")["HARDSHIP_INDEX"]

crime_rows = []
case_id = 10000000
dates = pd.date_range("2023-01-01", "2023-12-31", freq="D")

for _, area in areas.iterrows():
    area_num = area["COMMUNITY_AREA_NUMBER"]
    base_rate = 3 + (hardship.get(area_num, 50) / 100) * 12  # 3-15 incidents/day scaled by real hardship index
    n_incidents = int(np.random.poisson(base_rate) * 3)  # spread across the year, roughly

    for _ in range(n_incidents):
        crime_rows.append({
            "CASE_NUMBER": f"HZ{case_id}",
            "DATE": pd.Timestamp(np.random.choice(dates)).strftime("%m/%d/%Y"),
            "PRIMARY_TYPE": np.random.choice(PRIMARY_TYPES, p=[0.28, 0.18, 0.13, 0.10, 0.09, 0.08, 0.06, 0.04, 0.03, 0.01]),
            "ARREST": np.random.choice([True, False], p=[0.22, 0.78]),
            "DOMESTIC": np.random.choice([True, False], p=[0.15, 0.85]),
            "COMMUNITY_AREA_NUMBER": area_num,
            "COMMUNITY_AREA_NAME": area["COMMUNITY_AREA_NAME"],
        })
        case_id += 1

crime_df = pd.DataFrame(crime_rows)
crime_df.to_csv("data/ChicagoCrimeData.csv", index=False)
print(f"Generated {len(crime_df)} crime records (volume realistically scaled by REAL hardship index per area)")
