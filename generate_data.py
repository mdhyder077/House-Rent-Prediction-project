"""
Generate synthetic but realistic house rent dataset (4,000+ records)
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 4200

cities = {
    "Mumbai":    {"base": 55000, "std": 20000},
    "Delhi":     {"base": 40000, "std": 15000},
    "Bangalore": {"base": 38000, "std": 14000},
    "Hyderabad": {"base": 28000, "std": 10000},
    "Chennai":   {"base": 25000, "std": 9000},
    "Pune":      {"base": 22000, "std": 8000},
    "Kolkata":   {"base": 18000, "std": 7000},
    "Ahmedabad": {"base": 15000, "std": 6000},
}

city_names   = list(cities.keys())
city_weights = [0.20, 0.18, 0.18, 0.12, 0.10, 0.09, 0.08, 0.05]
city_col     = np.random.choice(city_names, size=N, p=city_weights)

furnishing_options = ["Unfurnished", "Semi-Furnished", "Fully Furnished"]
furnishing_col     = np.random.choice(furnishing_options, size=N, p=[0.35, 0.40, 0.25])

tenant_options = ["Bachelors", "Family", "Bachelors/Family"]
tenant_col     = np.random.choice(tenant_options, size=N, p=[0.30, 0.40, 0.30])

bhk_col        = np.random.choice([1, 2, 3, 4, 5], size=N, p=[0.20, 0.40, 0.28, 0.09, 0.03])
bathroom_col   = np.clip(bhk_col + np.random.choice([-1, 0, 1], size=N, p=[0.1, 0.7, 0.2]), 1, 6)
floor_col      = np.random.randint(0, 25, size=N)
total_floor_col= floor_col + np.random.randint(1, 10, size=N)
area_col       = (bhk_col * 350 + np.random.normal(0, 150, N)).clip(200, 5000).astype(int)
age_col        = np.random.choice([0, 1, 5, 10, 20, 30], size=N, p=[0.15, 0.20, 0.25, 0.20, 0.15, 0.05])
point_of_contact = np.random.choice(["Owner", "Agent", "Builder"], size=N, p=[0.45, 0.45, 0.10])

rent_col = np.zeros(N)
for i in range(N):
    city   = city_col[i]
    base   = cities[city]["base"]
    std    = cities[city]["std"]

    area_factor    = area_col[i] / 800
    bhk_factor     = bhk_col[i] * 0.25 + 0.75
    bath_factor    = 1 + (bathroom_col[i] - bhk_col[i]) * 0.05
    floor_factor   = 1 + min(floor_col[i], 10) * 0.015
    furnish_factor = {"Unfurnished": 0.80, "Semi-Furnished": 1.00, "Fully Furnished": 1.25}[furnishing_col[i]]
    age_factor     = max(0.70, 1 - age_col[i] * 0.012)

    rent = base * area_factor * bhk_factor * bath_factor * floor_factor * furnish_factor * age_factor
    rent += np.random.normal(0, std * 0.3)
    rent_col[i] = max(3000, rent)

df = pd.DataFrame({
    "BHK":             bhk_col,
    "Rent":            rent_col.round(-2).astype(int),
    "Size":            area_col,
    "Floor":           floor_col,
    "Total_Floors":    total_floor_col,
    "Area_Type":       np.random.choice(["Super Area", "Carpet Area", "Build Area"], N, p=[0.60, 0.30, 0.10]),
    "City":            city_col,
    "Furnishing_Status": furnishing_col,
    "Tenant_Preferred":  tenant_col,
    "Bathroom":        bathroom_col.astype(int),
    "Point_of_Contact": point_of_contact,
    "Property_Age":    age_col,
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/house_rent.csv", index=False)
print(f"✅ Dataset saved → data/house_rent.csv  ({len(df)} rows)")
print(df.head())
print(df.describe())
