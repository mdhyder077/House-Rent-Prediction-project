# 🏠 House Rent Prediction

A machine learning project that predicts house/apartment rent using XGBoost regression, deployed as an interactive Streamlit web application.

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| R² Score | **0.98** |
| RMSE | **₹5,758** |
| MAE | **₹4,020** |
| Training Records | **4,200+** |

## 🛠 Tech Stack

- **Python** — Core language
- **XGBoost** — Gradient boosted tree regression
- **scikit-learn** — Preprocessing pipeline, evaluation metrics
- **Streamlit** — Real-time prediction web interface
- **Pandas** — Data manipulation & feature engineering
- **Matplotlib** — Model analysis visualizations
- **Joblib** — Model serialization

## 🗂 Project Structure

```
house_rent_prediction/
├── app.py              # Streamlit web application
├── generate_data.py    # Synthetic dataset generator (4,200 records)
├── train_model.py      # XGBoost model training & evaluation
├── requirements.txt    # Python dependencies
├── data/
│   ├── house_rent.csv  # Generated dataset
│   └── plots/
│       └── model_analysis.png
└── models/
    ├── xgb_rent_pipeline.pkl   # Trained model + preprocessing pipeline
    └── meta.pkl                # Model metadata (metrics, column names)
```

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset
```bash
python generate_data.py
```

### 3. Train the model
```bash
python train_model.py
```

### 4. Launch the Streamlit app
```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`

## 🔑 Features Used

### Input Features
| Feature | Type | Description |
|---------|------|-------------|
| City | Categorical | 8 major Indian cities |
| BHK | Numeric | Number of bedrooms |
| Size | Numeric | Area in sq ft |
| Bathrooms | Numeric | Number of bathrooms |
| Floor | Numeric | Floor number |
| Total Floors | Numeric | Building height |
| Furnishing Status | Categorical | Unfurnished / Semi / Fully |
| Tenant Preferred | Categorical | Bachelors / Family / Both |
| Area Type | Categorical | Super / Carpet / Build |
| Point of Contact | Categorical | Owner / Agent / Builder |
| Property Age | Numeric | Years since construction |

### Engineered Features
- `Floor_Ratio` — Floor / (Total Floors + 1)
- `Area_per_BHK` — Size / BHK
- `Bath_per_BHK` — Bathrooms / BHK
- `Is_Top_Floor` — Binary flag
- `Is_Ground_Floor` — Binary flag

## 🏛 Model Architecture

```
Input Features
     ↓
ColumnTransformer
  ├── OrdinalEncoder (categorical columns)
  └── StandardScaler (numeric columns)
     ↓
XGBRegressor
  ├── n_estimators=500
  ├── learning_rate=0.05
  ├── max_depth=6
  ├── subsample=0.8
  └── colsample_bytree=0.8
     ↓
log(Rent) prediction → expm1 → Rent (₹)
```

> **Note:** Rent is log-transformed before training for better RMSE characteristics. Predictions are inverse-transformed with `np.expm1()`.

## 📈 Dataset

Synthetic dataset of 4,200 Indian rental properties covering:
- **8 cities**: Mumbai, Delhi, Bangalore, Hyderabad, Chennai, Pune, Kolkata, Ahmedabad
- **Rent range**: ₹3,000 – ₹3,79,400/month
- **Size range**: 200 – 5,000 sq ft
- **BHK range**: 1 – 5

Rent is calculated using a realistic formula based on city base rates, area, BHK count, furnishing, floor, and property age — with added noise for realism.
