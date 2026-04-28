"""
=============================================================================
  PHASE 6: DEPLOYMENT — Streamlit UI
  California Housing — Linear Regression Predictor
  Run with:  streamlit run app.py
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import streamlit as st
import joblib
import os

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Page configuration ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="CA Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for a premium look ──────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Gradient title */
.hero-title {
    font-size: 2.4rem; font-weight: 700; line-height: 1.2;
    background: linear-gradient(135deg, #2563EB 0%, #7C3AED 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: #6b7280; font-size: 1.05rem; margin-bottom: 1.5rem;
}

/* Metric card */
.metric-card {
    background: linear-gradient(135deg, #1e3a8a 0%, #4c1d95 100%);
    border-radius: 16px; padding: 1.6rem 2rem; text-align: center;
    box-shadow: 0 8px 32px rgba(37,99,235,0.18);
}
.metric-label { color: #93c5fd; font-size: 0.9rem; letter-spacing: 0.05em; }
.metric-value { color: #ffffff; font-size: 2.8rem; font-weight: 700; margin: 0.2rem 0; }
.metric-unit  { color: #c4b5fd; font-size: 0.85rem; }

/* Sidebar badges */
.badge {
    display: inline-block; background: #eff6ff; color: #1d4ed8;
    border-radius: 9999px; padding: 2px 10px; font-size: 0.78rem;
    font-weight: 600; margin-bottom: 0.4rem;
}
</style>
""", unsafe_allow_html=True)


# ── Load artefacts (self-bootstrapping for Streamlit Cloud) ────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_artefacts():
    """Load the LinearRegression model and StandardScaler.
    If pkl files are missing (e.g. fresh cloud container), train and save them
    automatically so the app works with zero manual setup.
    """
    model_path  = "linear_model.pkl"
    scaler_path = "scaler.pkl"

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        # ── Auto-train on cold start ───────────────────────────────────────
        with st.spinner("⚙️  First run — training model (takes ~5 s)…"):
            housing   = fetch_california_housing(as_frame=True)
            X_all     = housing.data
            y_all     = housing.target
            X_tr, _, y_tr, _ = train_test_split(
                X_all, y_all, test_size=0.20, random_state=42
            )
            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_tr)
            model   = LinearRegression().fit(X_tr_sc, y_tr)
            joblib.dump(model,  model_path)
            joblib.dump(scaler, scaler_path)
    else:
        model  = joblib.load(model_path)
        scaler = joblib.load(scaler_path)

    return model, scaler


model, scaler = load_artefacts()


# ── Build plots (cached so they only render once) ─────────────────────────
@st.cache_data(show_spinner="Generating plots…")
def build_plots():
    """Return a matplotlib Figure with the scatter+line and residuals panels."""
    housing = fetch_california_housing(as_frame=True)
    X_full  = housing.data
    y_full  = housing.target

    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y_full, test_size=0.20, random_state=42
    )

    # ── Full 8-feature model (for residuals) ──────────────────────────────
    sc8 = StandardScaler()
    Xtr8 = sc8.fit_transform(X_train)
    Xte8 = sc8.transform(X_test)
    m8   = LinearRegression().fit(Xtr8, y_train)
    y_pred = m8.predict(Xte8)
    residuals = y_test.values - y_pred

    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    # ── Univariate model on MedInc (for the line) ─────────────────────────
    sc1 = StandardScaler()
    Xtr1 = sc1.fit_transform(X_train[["MedInc"]].values)
    m1   = LinearRegression().fit(Xtr1, y_train)

    x_line_raw = np.linspace(X_full["MedInc"].min(),
                              X_full["MedInc"].max(), 300).reshape(-1, 1)
    y_line = m1.predict(sc1.transform(x_line_raw))

    # ── Sample 2 000 points for the scatter ───────────────────────────────
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X_full), size=2_000, replace=False)

    # ── Build figure ──────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 5), facecolor="#0f172a")
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    BLUE   = "#60a5fa"
    RED    = "#f87171"
    PURPLE = "#a78bfa"
    GRID   = "#334155"
    TEXT   = "#e2e8f0"

    def _style(ax, title, xlabel, ylabel):
        ax.set_facecolor("#1e293b")
        ax.set_title(title, color=TEXT, fontsize=12, pad=10, fontweight="bold")
        ax.set_xlabel(xlabel, color=TEXT, fontsize=10)
        ax.set_ylabel(ylabel, color=TEXT, fontsize=10)
        ax.tick_params(colors=TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID)
        ax.grid(True, color=GRID, linestyle="--", linewidth=0.6, alpha=0.7)

    # Panel 1 — Scatter + regression line ─────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.scatter(
        X_full["MedInc"].iloc[idx], y_full.iloc[idx],
        alpha=0.35, s=10, color=BLUE, edgecolors="none",
        label="Data samples (n=2 000)"
    )
    ax1.plot(
        x_line_raw.flatten(), y_line,
        color=RED, linewidth=2.5, label="OLS line (MedInc)"
    )
    _style(ax1,
           "Data Dots + Regression Line",
           "Median Income (tens of $1 000)",
           "Median House Value ($100k)")
    legend1 = ax1.legend(fontsize=9, facecolor="#334155", edgecolor="none")
    for text in legend1.get_texts():
        text.set_color(TEXT)

    # Annotation box with metrics ─────────────────────────────────────────
    ax1.text(
        0.97, 0.05,
        f"R²={r2:.3f}   MAE={mae:.3f}   MSE={mse:.3f}",
        transform=ax1.transAxes, ha="right", va="bottom",
        fontsize=8.5, color="#94a3b8",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", alpha=0.7)
    )

    # Panel 2 — Residuals distribution ────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.hist(residuals, bins=60, color=PURPLE, edgecolor="none", alpha=0.85)
    ax2.axvline(0, color=RED, linewidth=2.0, linestyle="--", label="Zero residual")
    _style(ax2,
           "Residuals Distribution (Full 8-feature Model)",
           "Residual  (Actual − Predicted, $100k)",
           "Frequency")
    legend2 = ax2.legend(fontsize=9, facecolor="#334155", edgecolor="none")
    for text in legend2.get_texts():
        text.set_color(TEXT)

    fig.suptitle(
        "California Housing — Linear Regression Analysis",
        color=TEXT, fontsize=14, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    return fig, r2, mae, mse


# ── Feature metadata (name, description, min, max, default) ───────────────
FEATURE_META = {
    "MedInc":      ("Median Income",              0.5,  15.0,  3.87,  "tens of thousands USD"),
    "HouseAge":    ("House Age",                  1.0,  52.0,  28.6,  "years"),
    "AveRooms":    ("Avg. Rooms / Household",     1.0,  20.0,   5.43, "rooms"),
    "AveBedrms":   ("Avg. Bedrooms / Household",  0.5,   5.0,   1.10, "bedrooms"),
    "Population":  ("Block Population",          10.0,3500.0,1425.0,  "people"),
    "AveOccup":    ("Avg. Household Occupancy",   1.0,  10.0,   3.07, "persons"),
    "Latitude":    ("Latitude",                  32.5,  42.0,  35.6,  "°N"),
    "Longitude":   ("Longitude",               -124.5,-114.0,-119.6,  "°E"),
}

FEATURE_KEYS = list(FEATURE_META.keys())

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — Input Controls
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="badge">CRISP-DM · Phase 6</div>', unsafe_allow_html=True)
    st.markdown("## 🏠 Property Features")
    st.markdown("Adjust the sliders to describe the census block group, then click **Predict**.")
    st.markdown("---")

    user_inputs = {}
    for key, (label, lo, hi, default, unit) in FEATURE_META.items():
        user_inputs[key] = st.slider(
            label=f"{label}  ({unit})",
            min_value=float(lo),
            max_value=float(hi),
            value=float(default),
            step=round((hi - lo) / 100, 3),
            key=key,
        )

    st.markdown("---")
    predict_clicked = st.button("🔮  Predict House Value", use_container_width=True, type="primary")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN PANEL — Tabbed layout
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">California Housing Price Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">'
    'A Linear Regression model trained on the <strong>California Housing dataset</strong> '
    '(CRISP-DM Phase 6 — Deployment).  Adjust the feature sliders in the sidebar and hit <em>Predict</em>.'
    '</div>',
    unsafe_allow_html=True,
)

# ── Model info strip ───────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Algorithm",   "Linear Regression")
c2.metric("Library",     "scikit-learn")
c3.metric("Features",    "8")
c4.metric("Dataset",     "CA Housing")

st.markdown("---")

tab_predict, tab_viz = st.tabs(["🔮 Predictor", "📊 Model Visualisations"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Predictor
# ─────────────────────────────────────────────────────────────────────────────
with tab_predict:
    if predict_clicked:
        # Build the feature vector in the correct column order
        feature_vector = np.array([[user_inputs[k] for k in FEATURE_KEYS]])

        # Apply the same scaler used during training
        feature_scaled = scaler.transform(feature_vector)

        # Predict
        prediction = model.predict(feature_scaled)[0]
        prediction = float(np.clip(prediction, 0.15, 10.0))
        price_usd  = prediction * 100_000

        # ── Result card ───────────────────────────────────────────────────
        _, col, _ = st.columns([1, 2, 1])
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">ESTIMATED MEDIAN HOUSE VALUE</div>
                <div class="metric-value">${price_usd:,.0f}</div>
                <div class="metric-unit">({prediction:.4f} × $100 000 units)</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # ── Feature summary table ──────────────────────────────────────────
        st.markdown("#### 📋 Input Feature Summary")
        rows = [
            {"Feature": FEATURE_META[k][0], "Value": round(user_inputs[k], 3), "Unit": FEATURE_META[k][4]}
            for k in FEATURE_KEYS
        ]
        st.table(rows)

        st.info(
            f"**Interpretation:** Based on the selected feature values, the Linear Regression "
            f"model estimates the **median house value** for this census block group to be "
            f"**${price_usd:,.0f}**.  The most influential feature (positive) is typically "
            f"*Median Income* — higher income neighbourhoods command significantly higher prices."
        )

    else:
        st.markdown("""
        ### 👈 How to use this app
        1. Use the **sidebar sliders** to set property / neighbourhood features.
        2. Click **🔮 Predict House Value**.
        3. The estimated median house value will appear here.

        ---
        #### About the model
        | Detail | Value |
        |--------|-------|
        | Workflow | CRISP-DM (6 phases) |
        | Algorithm | Ordinary Least Squares Linear Regression |
        | Training data | 80 % of California Housing (~16 512 samples) |
        | Test data | 20 % of California Housing (~4 128 samples) |
        | Target variable | Median house value (in $ 100 000 units) |
        | Scaling | StandardScaler (μ=0, σ=1) |

        > **Run `python model.py` first** if you haven't already — it trains the model
        > and saves `linear_model.pkl` and `scaler.pkl` to disk.
        """)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Model Visualisations
# ─────────────────────────────────────────────────────────────────────────────
with tab_viz:
    st.markdown("### 📊 Model Visualisations")
    st.markdown(
        "**Left panel** — 2 000 random data samples plotted as *Median Income* vs "
        "*Median House Value*, with an OLS regression line showing the linear trend.  "
        "**Right panel** — residuals from the full 8-feature model; a bell shape "
        "centred near zero confirms healthy, approximately normal errors."
    )

    fig, r2, mae, mse = build_plots()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("---")
    st.markdown("#### 📐 Full Model Metrics (8 features, test set)")
    m1, m2, m3 = st.columns(3)
    m1.metric("R²  (R-squared)",       f"{r2:.4f}",  help="Proportion of variance explained")
    m2.metric("MAE (Mean Abs. Error)", f"{mae:.4f}", help="Average prediction error in $100k units")
    m3.metric("MSE (Mean Sq. Error)",  f"{mse:.4f}", help="Variance of prediction errors")

    st.caption(
        "💡 The regression line is fitted on **MedInc alone** (strongest single predictor, r ≈ 0.69) "
        "to give a clear 2D view.  All metrics above use the full 8-feature model."
    )

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Built with scikit-learn · Streamlit · CRISP-DM methodology")
