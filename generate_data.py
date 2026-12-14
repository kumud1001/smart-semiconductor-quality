
import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)

np.random.seed(42)

n = 5000

df = pd.DataFrame({
    "temperature": np.random.normal(65, 5, n),
    "pressure": np.random.normal(30, 3, n),
    "vibration": np.random.normal(2, 0.7, n),
    "defect_rate": np.random.uniform(0, 15, n),
    "process_time": np.random.normal(120, 15, n),
    "equipment_age": np.random.randint(1, 100, n)
})

# Simulated manufacturing quality rule
risk = (
    0.04 * np.maximum(df["temperature"] - 70, 0)
    + 0.08 * np.maximum(df["pressure"] - 32, 0)
    + 0.8 * df["vibration"]
    + 0.35 * df["defect_rate"]
    + 0.015 * df["equipment_age"]
)

probability = 1 / (1 + np.exp(-(risk - 5)))

df["quality"] = (
    np.random.random(n) > probability
).astype(int)

df.to_csv("data/manufacturing_data.csv", index=False)

print("Manufacturing dataset generated!")
print(df.head())
print("\nQuality distribution:")
print(df["quality"].value_counts())
