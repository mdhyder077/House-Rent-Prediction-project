"""
Train XGBoost regression model for house rent prediction.
Saves model + preprocessing pipeline to models/
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib, os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from xgboost import XGBRegressor

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("data/house_rent.csv")
print(f"Loaded {len(df)} rows, {df.shape[1]} columns")

# ── Feature engineering ───────────────────────────────────────────────────────
df["Floor_Ratio"]     = df["Floor"] / (df["Total_Floors"] + 1)
df["Area_per_BHK"]    = df["Size"] / df["BHK"]
df["Bath_per_BHK"]    = df["Bathroom"] / df["BHK"]
df["Is_Top_Floor"]    = (df["Floor"] == df["Total_Floors"]).astype(int)
df["Is_Ground_Floor"] = (df["Floor"] == 0).astype(int)

target = "Rent"
cat_cols = ["City", "Furnishing_Status", "Tenant_Preferred",
            "Area_Type", "Point_of_Contact"]
num_cols = ["BHK", "Size", "Floor", "Total_Floors", "Bathroom",
            "Property_Age", "Floor_Ratio", "Area_per_BHK",
            "Bath_per_BHK", "Is_Top_Floor", "Is_Ground_Floor"]

X = df[cat_cols + num_cols]
y = np.log1p(df[target])          # log-transform rent for better RMSE

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Preprocessing pipeline ─────────────────────────────────────────────────────
preprocessor = ColumnTransformer([
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
    ("num", StandardScaler(), num_cols),
])

xgb = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)

pipe = Pipeline([("prep", preprocessor), ("model", xgb)])

# ── Train ──────────────────────────────────────────────────────────────────────
print("Training XGBoost …")
pipe.fit(X_train, y_train)

# ── Evaluate ───────────────────────────────────────────────────────────────────
y_pred_log = pipe.predict(X_test)
y_pred     = np.expm1(y_pred_log)
y_true     = np.expm1(y_test)

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae  = mean_absolute_error(y_true, y_pred)
r2   = r2_score(y_true, y_pred)

print(f"\n📊 Test Metrics")
print(f"   R²   = {r2:.4f}")
print(f"   RMSE = ₹{rmse:,.0f}")
print(f"   MAE  = ₹{mae:,.0f}")

# ── Save model ─────────────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
joblib.dump(pipe, "models/xgb_rent_pipeline.pkl")
joblib.dump({"cat_cols": cat_cols, "num_cols": num_cols,
             "r2": r2, "rmse": rmse, "mae": mae}, "models/meta.pkl")
print("\n✅ Model saved → models/xgb_rent_pipeline.pkl")

# ── Plots ──────────────────────────────────────────────────────────────────────
os.makedirs("data/plots", exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("House Rent Prediction — Model Analysis", fontsize=16, fontweight="bold")

# 1. Actual vs Predicted
ax = axes[0, 0]
ax.scatter(y_true, y_pred, alpha=0.3, s=15, color="#3b82f6")
lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
ax.plot(lims, lims, "r--", lw=1.5, label="Perfect fit")
ax.set_xlabel("Actual Rent (₹)"); ax.set_ylabel("Predicted Rent (₹)")
ax.set_title(f"Actual vs Predicted  (R²={r2:.3f})")
ax.legend(); ax.ticklabel_format(style="plain", axis="both")

# 2. Residuals
ax = axes[0, 1]
residuals = y_true - y_pred
ax.scatter(y_pred, residuals, alpha=0.3, s=15, color="#f59e0b")
ax.axhline(0, color="red", lw=1.5, linestyle="--")
ax.set_xlabel("Predicted Rent (₹)"); ax.set_ylabel("Residual (₹)")
ax.set_title("Residual Plot"); ax.ticklabel_format(style="plain", axis="both")

# 3. Feature importance
ax = axes[1, 0]
feat_names = cat_cols + num_cols
importances = pipe.named_steps["model"].feature_importances_
idx = np.argsort(importances)[-12:]
ax.barh([feat_names[i] for i in idx], importances[idx], color="#10b981")
ax.set_title("Top Feature Importances"); ax.set_xlabel("Importance Score")

# 4. Rent distribution by city
ax = axes[1, 1]
city_avg = df.groupby("City")["Rent"].median().sort_values(ascending=False)
bars = ax.bar(city_avg.index, city_avg.values / 1000, color="#8b5cf6")
ax.set_title("Median Rent by City"); ax.set_ylabel("Median Rent (₹ thousands)")
ax.set_xlabel("City"); ax.tick_params(axis="x", rotation=30)
for bar, val in zip(bars, city_avg.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"₹{val/1000:.0f}K", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("data/plots/model_analysis.png", dpi=150, bbox_inches="tight")
print("✅ Analysis plot → data/plots/model_analysis.png")
