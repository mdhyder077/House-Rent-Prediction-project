"""
House Rent Prediction — Streamlit App
Run: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib, os

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="House Rent Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
def inject_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
    
    html, body, [class*="css"] { font-family: 'Sora', sans-serif; }
    
    /* Dark gradient background */
    .stApp { background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #0d1b2a 100%); }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(255,255,255,0.04) !important;
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label,
    [data-testid="stSidebar"] .stNumberInput label { color: #94a3b8 !important; font-size: 0.8rem !important; }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(139,92,246,0.10));
        border: 1px solid rgba(99,102,241,0.30);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        backdrop-filter: blur(10px);
    }
    .metric-card h2 { color: #818cf8; font-size: 2rem; margin: 0; font-family: 'JetBrains Mono', monospace; }
    .metric-card p  { color: #94a3b8; margin: 0.25rem 0 0; font-size: 0.85rem; }
    
    /* Prediction result */
    .prediction-box {
        background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(6,182,212,0.10));
        border: 2px solid rgba(16,185,129,0.4);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .prediction-box .rent { font-size: 3rem; font-weight: 700; color: #34d399;
        font-family: 'JetBrains Mono', monospace; }
    .prediction-box .label { color: #6ee7b7; font-size: 0.9rem; margin-top: 0.25rem; }
    .prediction-box .range { color: #94a3b8; font-size: 0.85rem; margin-top: 0.5rem; }
    
    /* Section header */
    .section-header { color: #c7d2fe; font-size: 1.1rem; font-weight: 600;
        border-left: 3px solid #6366f1; padding-left: 0.75rem; margin: 1.5rem 0 1rem; }
    
    /* Hero */
    .hero-title { font-size: 2.5rem; font-weight: 700;
        background: linear-gradient(90deg, #818cf8, #34d399);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text; }
    .hero-sub { color: #64748b; font-size: 1rem; margin-top: 0.25rem; }
    
    /* Plot area */
    .plot-container { border-radius: 12px; overflow: hidden;
        border: 1px solid rgba(255,255,255,0.08); }
    
    /* Confidence bar */
    .conf-bar-wrap { background: rgba(255,255,255,0.06); border-radius: 8px;
        padding: 0.75rem 1rem; margin: 0.5rem 0; }
    .conf-label { color: #94a3b8; font-size: 0.8rem; margin-bottom: 0.4rem; }
    .conf-bar { height: 6px; background: rgba(255,255,255,0.08); border-radius: 4px; }
    .conf-fill { height: 100%; border-radius: 4px;
        background: linear-gradient(90deg, #6366f1, #34d399); }
    
    /* Override streamlit defaults */
    div[data-testid="stButton"] > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        color: white !important; border: none !important;
        border-radius: 10px !important; font-weight: 600 !important;
        font-family: 'Sora', sans-serif !important;
        padding: 0.6rem 2rem !important; width: 100%; font-size: 1rem !important;
        transition: all 0.2s ease !important;
    }
    h1,h2,h3 { color: #e2e8f0 !important; }
    p, li { color: #94a3b8 !important; }
    </style>
    """, unsafe_allow_html=True)

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    pipe = joblib.load("models/xgb_rent_pipeline.pkl")
    meta = joblib.load("models/meta.pkl")
    return pipe, meta

# ── Load dataset ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("data/house_rent.csv")

# Initialize session state
if "pred" not in st.session_state:
    st.session_state["pred"] = None

# Load data and model
pipe, meta = load_model()
df = load_data()

# Inject CSS after page loads
inject_custom_css()

# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — Inputs
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🏠 Property Details")
    st.markdown("---")

    city = st.selectbox("City", sorted(df["City"].unique()))
    bhk = st.selectbox("BHK (Bedrooms)", [1, 2, 3, 4, 5], index=1)
    size = st.slider("Size (sq ft)", 200, 5000, 850, step=50)
    bathroom = st.selectbox("Bathrooms", [1, 2, 3, 4, 5, 6], index=1)

    st.markdown("---")
    furnishing = st.selectbox("Furnishing Status",
        ["Unfurnished", "Semi-Furnished", "Fully Furnished"], index=1)
    tenant = st.selectbox("Tenant Preferred",
        ["Bachelors", "Family", "Bachelors/Family"], index=2)
    area_type = st.selectbox("Area Type",
        ["Super Area", "Carpet Area", "Build Area"])
    contact = st.selectbox("Point of Contact",
        ["Owner", "Agent", "Builder"])

    st.markdown("---")
    floor = st.number_input("Floor Number", 0, 40, 3)
    total_floors = st.number_input("Total Floors in Building", 1, 50, 10)
    property_age = st.selectbox("Property Age (years)", [0, 1, 5, 10, 20, 30])

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Rent")

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN CONTENT
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="hero-title">🏠 House Rent Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">XGBoost · scikit-learn · Trained on 4,200+ property records</div>', unsafe_allow_html=True)

st.markdown("---")

# Model stats row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="metric-card">
        <h2>{meta['r2']:.3f}</h2><p>R² Score</p>
    </div>""", unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="metric-card">
        <h2>{meta['rmse']:,.0f}</h2><p>RMSE</p>
    </div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""
    <div class="metric-card">
        <h2>{meta['mae']:,.0f}</h2><p>MAE</p>
    </div>""", unsafe_allow_html=True)
with col4:
    st.markdown(f"""
    <div class="metric-card">
        <h2>4,200</h2><p>Training Records</p>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Prediction ─────────────────────────────────────────────────────────────────
def make_prediction(city, bhk, size, bathroom, furnishing, tenant, area_type, 
                   contact, floor, total_floors, property_age):
    total_f = max(total_floors, floor + 1)
    row = pd.DataFrame([{
        "BHK": bhk,
        "Size": size,
        "Floor": floor,
        "Total_Floors": total_f,
        "Area_Type": area_type,
        "City": city,
        "Furnishing_Status": furnishing,
        "Tenant_Preferred": tenant,
        "Bathroom": bathroom,
        "Point_of_Contact": contact,
        "Property_Age": property_age,
        "Floor_Ratio": floor / (total_f + 1),
        "Area_per_BHK": size / bhk,
        "Bath_per_BHK": bathroom / bhk,
        "Is_Top_Floor": int(floor == total_f),
        "Is_Ground_Floor": int(floor == 0),
    }])
    log_pred = pipe.predict(row)[0]
    pred = np.expm1(log_pred)
    low = pred * 0.88
    high = pred * 1.12
    return int(pred), int(low), int(high)

# Handle prediction
if predict_btn:
    with st.spinner("🔮 Predicting rent..."):
        pred, low, high = make_prediction(
            city, bhk, size, bathroom, furnishing, tenant, 
            area_type, contact, floor, total_floors, property_age
        )
        st.session_state["pred"] = (pred, low, high)
        st.session_state["inputs"] = {
            "city": city, "bhk": bhk, "size": size, "bathroom": bathroom,
            "floor": f"{floor}/{total_floors}", "furnishing": furnishing,
            "property_age": f"{property_age} yrs"
        }
        st.success("✅ Prediction complete!")

# Show prediction results
if st.session_state["pred"] is not None:
    pred, low, high = st.session_state["pred"]
    inputs = st.session_state["inputs"]
    
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown(f"""
        <div class="prediction-box">
            <div class="label">ESTIMATED MONTHLY RENT</div>
            <div class="rent">₹{pred:,}</div>
            <div class="range">Likely range: ₹{low:,} – ₹{high:,} / month</div>
        </div>""", unsafe_allow_html=True)

        # Input Summary
        st.markdown('<div class="section-header">Input Summary</div>', unsafe_allow_html=True)
        facts = {
            "City": inputs["city"], 
            "BHK": inputs["bhk"], 
            "Size": f"{inputs['size']} sq ft",
            "Bathrooms": inputs["bathroom"], 
            "Floor": inputs["floor"],
            "Furnishing": inputs["furnishing"], 
            "Property Age": inputs["property_age"],
        }
        fc1, fc2 = st.columns(2)
        items = list(facts.items())
        for i, (k, v) in enumerate(items):
            (fc1 if i % 2 == 0 else fc2).markdown(
                f"<div style='color:#64748b;font-size:0.78rem'>{k}</div>"
                f"<div style='color:#e2e8f0;font-size:0.92rem;margin-bottom:0.6rem'>{v}</div>",
                unsafe_allow_html=True)

    with right:
        # City comparison mini chart - FIXED COLOR
        st.markdown('<div class="section-header">City Comparison</div>', unsafe_allow_html=True)
        city_stats = df.groupby("City")["Rent"].median().sort_values(ascending=True)
        colors = ["#34d399" if c == inputs["city"] else "#4338ca" for c in city_stats.index]

        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        bars = ax.barh(city_stats.index, city_stats.values / 1000, color=colors,
                       height=0.6, edgecolor="none")
        ax.set_xlabel("Median Rent (₹ thousands)", color="#64748b", fontsize=8)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.xaxis.grid(True, color=(1,1,1,0.06), linestyle="-", linewidth=0.8)  # ✅ FIXED
        ax.set_axisbelow(True)
        green = mpatches.Patch(color="#34d399", label=inputs["city"])
        ax.legend(handles=[green], loc="lower right", fontsize=7,
                  facecolor="none", edgecolor="#334155", labelcolor="#e2e8f0")
        plt.tight_layout(pad=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

else:
    st.info("👈 Please select property details in the sidebar and click **Predict Rent**")

# ── Analytics section ──────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">📊 Dataset Analytics</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Rent Distribution", "Feature Analysis", "Model Performance"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_alpha(0); ax.set_facecolor("none")
        data = df["Rent"][df["Rent"] < 200000]
        ax.hist(data / 1000, bins=40, color="#6366f1", alpha=0.8, edgecolor="none")
        ax.set_xlabel("Rent (₹ thousands)", color="#64748b", fontsize=9)
        ax.set_ylabel("Count", color="#64748b", fontsize=9)
        ax.set_title("Rent Distribution", color="#c7d2fe", fontsize=10, fontweight="600")
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.yaxis.grid(True, color=(1,1,1,0.06))  # ✅ FIXED
        ax.set_axisbelow(True)
        plt.tight_layout(pad=0.3); st.pyplot(fig, use_container_width=True); plt.close()

    with c2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_alpha(0); ax.set_facecolor("none")
        furn_rent = df.groupby("Furnishing_Status")["Rent"].median() / 1000
        bars = ax.bar(furn_rent.index, furn_rent.values,
                      color=["#f59e0b", "#6366f1", "#10b981"], width=0.5)
        ax.set_title("Median Rent by Furnishing", color="#c7d2fe", fontsize=10, fontweight="600")
        ax.set_ylabel("Median Rent (₹K)", color="#64748b", fontsize=9)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.yaxis.grid(True, color=(1,1,1,0.06)); ax.set_axisbelow(True)  # ✅ FIXED
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"₹{bar.get_height():.0f}K", ha="center", va="bottom",
                    fontsize=8, color="#94a3b8")
        plt.tight_layout(pad=0.3); st.pyplot(fig, use_container_width=True); plt.close()

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_alpha(0); ax.set_facecolor("none")
        bhk_rent = df.groupby("BHK")["Rent"].median() / 1000
        ax.plot(bhk_rent.index, bhk_rent.values, "o-", color="#6366f1", lw=2, ms=8)
        ax.fill_between(bhk_rent.index, bhk_rent.values, alpha=0.15, color="#6366f1")
        ax.set_xlabel("BHK", color="#64748b", fontsize=9)
        ax.set_ylabel("Median Rent (₹K)", color="#64748b", fontsize=9)
        ax.set_title("BHK vs Median Rent", color="#c7d2fe", fontsize=10, fontweight="600")
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.yaxis.grid(True, color=(1,1,1,0.06)); ax.set_axisbelow(True)  # ✅ FIXED
        plt.tight_layout(pad=0.3); st.pyplot(fig, use_container_width=True); plt.close()

    with c2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_alpha(0); ax.set_facecolor("none")
        sample = df.sample(500, random_state=42)
        ax.scatter(sample["Size"], sample["Rent"] / 1000, alpha=0.4, s=12,
                   color="#10b981", edgecolors="none")
        ax.set_xlabel("Size (sq ft)", color="#64748b", fontsize=9)
        ax.set_ylabel("Rent (₹K)", color="#64748b", fontsize=9)
        ax.set_title("Size vs Rent", color="#c7d2fe", fontsize=10, fontweight="600")
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.yaxis.grid(True, color=(1,1,1,0.06)); ax.set_axisbelow(True)  # ✅ FIXED
        plt.tight_layout(pad=0.3); st.pyplot(fig, use_container_width=True); plt.close()

with tab3:
    if os.path.exists("data/plots/model_analysis.png"):
        st.image("data/plots/model_analysis.png", use_container_width=True)
    else:
        st.info("Run train_model.py to generate analysis plots.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#334155; font-size:0.78rem; padding:0.5rem 0'>
    🏠 House Rent Predictor &nbsp;·&nbsp; XGBoost + scikit-learn + Streamlit
    &nbsp;·&nbsp; 4,200+ property records &nbsp;·&nbsp; R²=0.98
</div>""", unsafe_allow_html=True)