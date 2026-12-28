import os
import numpy as np
import pandas as pd

np.random.seed(42)

n = 3000

charger_types = ["AC", "DC Fast", "Ultra Fast"]

data = pd.DataFrame({
    "session_id": range(1, n + 1),
    "station_id": np.random.choice(
        ["ST001", "ST002", "ST003", "ST004", "ST005"],
        n
    ),
    "charger_type": np.random.choice(
        charger_types, n, p=[0.4, 0.4, 0.2]
    ),
    "start_time": pd.date_range(
        "2025-01-01", periods=n, freq="3h"
    ),
    "duration_hours": np.round(
        np.random.uniform(0.25, 4, n), 2
    ),
    "charger_age_years": np.round(
        np.random.uniform(0.5, 12, n), 1
    ),
    "temperature_c": np.round(
        np.random.normal(30, 7, n), 1
    ),
    "daily_sessions": np.random.randint(5, 65, n),
    "maintenance_days_ago": np.random.randint(1, 400, n),
    "electricity_price": np.round(
        np.random.uniform(5, 15, n), 2
    )
})

power_map = {
    "AC": (7, 22),
    "DC Fast": (30, 100),
    "Ultra Fast": (100, 250)
}

data["rated_power_kw"] = data["charger_type"].map(
    lambda x: np.random.uniform(*power_map[x])
).round(2)

data["energy_kwh"] = (
    data["rated_power_kw"] *
    data["duration_hours"] *
    np.random.uniform(0.65, 0.95, n)
).round(2)

data["utilization_rate"] = (
    data["daily_sessions"] / 65
).clip(0, 1).round(2)

data["peak_hour"] = (
    data["start_time"].dt.hour.between(17, 21).astype(int)
)

risk_score = (
    0.10 * data["charger_age_years"] +
    0.025 * data["temperature_c"].clip(lower=0) +
    0.015 * data["daily_sessions"] +
    0.004 * data["maintenance_days_ago"] +
    0.8 * data["utilization_rate"] - 3.5
)

failure_probability = (
    1 / (1 + np.exp(-risk_score))
).clip(0.02, 0.85)

data["failure_next_7_days"] = (
    np.random.random(n) < failure_probability
).astype(int)

os.makedirs("data", exist_ok=True)

data.to_csv(
    "data/ev_charging_data.csv",
    index=False
)

print("EV charging dataset generated successfully!")
print("Total records:", len(data))
print("\nDataset preview:")
print(data.head())
print("\nFailure distribution:")
print(data["failure_next_7_days"].value_counts())
print("\nSaved to: data/ev_charging_data.csv")
