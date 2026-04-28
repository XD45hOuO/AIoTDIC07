"""
=============================================================================
  CRISP-DM Linear Regression — California Housing Dataset
  Phases: Business Understanding → Data Understanding → Data Preparation
          → Modeling → Evaluation
=============================================================================
  Author  : Senior Data Scientist Template
  Dataset : California Housing (fetch_california_housing)
  Model   : scikit-learn LinearRegression
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1: BUSINESS UNDERSTANDING
# ─────────────────────────────────────────────────────────────────────────────
# Problem Statement:
#   A real-estate analytics firm wants to predict the median house value
#   (in hundreds of thousands of USD) for census block groups in California,
#   based on socio-economic and geographic features.  The model will power an
#   internal pricing tool used by property valuers and loan officers.
#
# Success Criteria:
#   • R² ≥ 0.60  on the held-out test set (explains ≥ 60 % of variance).
#   • MAE ≤ 0.60  (median price error of ≤ $60 000 on unseen data).
#   A higher R² and lower MAE/MSE indicate a more useful model.
# ─────────────────────────────────────────────────────────────────────────────

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2: DATA UNDERSTANDING
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 65)
print("  PHASE 2: DATA UNDERSTANDING")
print("=" * 65)

# 2.1 Load dataset ─────────────────────────────────────────────────
housing = fetch_california_housing(as_frame=True)
df = housing.frame                        # full DataFrame incl. target
X = housing.data                          # feature matrix
y = housing.target                        # target: median house value ($100k)

print(f"\n[INFO] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"[INFO] Features : {list(X.columns)}")
print(f"[INFO] Target   : MedHouseVal (median house value in $100k units)\n")

# 2.2 Basic statistics ─────────────────────────────────────────────
print("── Descriptive Statistics ──────────────────────────────────")
print(df.describe().round(3))

# 2.3 Missing values ───────────────────────────────────────────────
print("\n── Missing Values ──────────────────────────────────────────")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "  ✓ No missing values found.")

# 2.4 Correlation heatmap (saved as PNG, not blocking) ─────────────
print("\n[INFO] Saving correlation heatmap → correlation_heatmap.png")
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Heatmap — California Housing")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=120)
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3: DATA PREPARATION
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("  PHASE 3: DATA PREPARATION")
print("=" * 65)

# 3.1 Data cleaning ────────────────────────────────────────────────
# The California Housing dataset from sklearn is pre-cleaned; no
# duplicates or missing values exist.  In production you would apply
# imputation (SimpleImputer) or row-dropping here.

# 3.2 Train / Test split ───────────────────────────────────────────
# 80 % training data, 20 % test data; random_state ensures reproducibility.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"\n[INFO] Train set : {X_train.shape[0]} samples")
print(f"[INFO] Test  set : {X_test.shape[0]} samples")

# 3.3 Feature Scaling ──────────────────────────────────────────────
# WHY scaling?
#   Linear Regression uses gradient-based optimisation internally
#   (and distance-based regularisers in extensions like Ridge).
#   Features with very different magnitudes (e.g. 'Population' ~3000 vs
#   'AveRooms' ~5) can cause the solver to converge slowly or produce
#   poorly interpretable coefficients.  StandardScaler (z-score
#   normalisation) transforms each feature to μ=0, σ=1, ensuring equal
#   contribution to the loss function.
#
#   IMPORTANT: fit the scaler ONLY on X_train to prevent data leakage;
#   then apply the same learned parameters to X_test.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit + transform on train
X_test_scaled  = scaler.transform(X_test)        # transform-only on test

print("\n[INFO] StandardScaler applied: μ=0, σ=1 normalisation complete.")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4: MODELING
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("  PHASE 4: MODELING")
print("=" * 65)

# 4.1 Initialise and train the model ───────────────────────────────
model = LinearRegression()
model.fit(X_train_scaled, y_train)

print("\n[INFO] LinearRegression model trained successfully.")
print("\n── Learned Coefficients ────────────────────────────────────")
coef_df = pd.DataFrame({
    "Feature"    : X.columns,
    "Coefficient": model.coef_.round(4)
}).sort_values("Coefficient", ascending=False)
print(coef_df.to_string(index=False))
print(f"\n  Intercept : {model.intercept_:.4f}")

# 4.2 Persist the trained artefacts for the Streamlit app ──────────
joblib.dump(model,  "linear_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\n[INFO] Model  → linear_model.pkl")
print("[INFO] Scaler → scaler.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5: EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("  PHASE 5: EVALUATION")
print("=" * 65)

# 5.1 Generate predictions on the held-out test set ────────────────
y_pred = model.predict(X_test_scaled)

# 5.2 Compute metrics ──────────────────────────────────────────────
mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print(f"""
┌─────────────────────────────────────────────┐
│           MODEL PERFORMANCE METRICS         │
├──────────────────────────┬──────────────────┤
│  MAE  (Mean Abs. Error)  │  {mae:>14.4f}  │
│  MSE  (Mean Sq. Error)   │  {mse:>14.4f}  │
│  RMSE (Root MSE)         │  {rmse:>14.4f}  │
│  R²   (R-squared)        │  {r2:>14.4f}  │
└──────────────────────────┴──────────────────┘
""")

# 5.3 Metric interpretations ───────────────────────────────────────
print("── Metric Interpretations ──────────────────────────────────")
print(f"  MAE  = {mae:.4f}  → On average the model's prediction is off by"
      f" ${mae*100_000:,.0f}.")
print(f"  MSE  = {mse:.4f}  → Variance in prediction errors (penalises"
      f" large outliers harder than MAE).")
print(f"  RMSE = {rmse:.4f}  → Same unit as target; typical error is"
      f" ≈ ${rmse*100_000:,.0f}.")
print(f"  R²   = {r2:.4f}  → The model explains"
      f" {r2*100:.1f}% of variance in house prices.")
print(f"\n  {'✓ SUCCESS' if r2 >= 0.60 else '✗ BELOW TARGET'}: "
      f"R² {'≥' if r2 >= 0.60 else '<'} 0.60 (target threshold)")
print(f"  {'✓ SUCCESS' if mae <= 0.60 else '✗ BELOW TARGET'}: "
      f"MAE {'≤' if mae <= 0.60 else '>'} 0.60 (target threshold)")

# 5.4 Actual vs Predicted scatter (saved as PNG) ───────────────────
print("\n[INFO] Saving residual plot → actual_vs_predicted.png")
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, alpha=0.4, edgecolors="none", color="#2563EB")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], "r--", lw=1.5, label="Perfect fit")
plt.xlabel("Actual Median House Value ($100k)")
plt.ylabel("Predicted Median House Value ($100k)")
plt.title("Actual vs Predicted — California Housing")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=120)
plt.close()

# 5.5 Scatter plot: data dots + regression line ────────────────────
# Because we have 8 features we cannot draw a single regression line
# through all of them.  Instead we visualise the most correlated
# feature (MedInc) on the x-axis, plot every sample as a dot, and
# overlay a simple univariate OLS line so the classic "data + line"
# relationship is immediately visible.
print("\n[INFO] Saving regression plot → regression_plot.png")

# --- Univariate model on MedInc (for the regression line only) ----
medinc_train = X_train[["MedInc"]].values
medinc_test  = X_test[["MedInc"]].values

uni_scaler = StandardScaler()
medinc_train_sc = uni_scaler.fit_transform(medinc_train)
medinc_test_sc  = uni_scaler.transform(medinc_test)

uni_model = LinearRegression()
uni_model.fit(medinc_train_sc, y_train)

# Generate smooth line across the full MedInc range
x_line_raw = np.linspace(X["MedInc"].min(), X["MedInc"].max(), 300).reshape(-1, 1)
x_line_sc  = uni_scaler.transform(x_line_raw)
y_line     = uni_model.predict(x_line_sc)

# --- Figure with two panels -------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("California Housing — Linear Regression Analysis", fontsize=14, fontweight="bold")

# Panel 1 ── Scatter dots + regression line ──────────────────────────
ax1 = axes[0]
# Use a random 2 000-point subsample so the plot isn't overcrowded
sample_idx = np.random.default_rng(0).choice(len(X), size=2_000, replace=False)
ax1.scatter(
    X["MedInc"].iloc[sample_idx],
    y.iloc[sample_idx],
    alpha=0.35, s=12, color="#2563EB", edgecolors="none",
    label="Data samples (n=2 000)"
)
ax1.plot(
    x_line_raw.flatten(), y_line,
    color="#DC2626", linewidth=2.5, label="OLS regression line (MedInc)"
)
ax1.set_xlabel("Median Income (tens of $1 000)", fontsize=11)
ax1.set_ylabel("Median House Value ($100k)", fontsize=11)
ax1.set_title("Data Dots + Regression Line", fontsize=12)
ax1.legend(fontsize=9)
ax1.grid(True, linestyle="--", alpha=0.4)

# Panel 2 ── Residuals distribution ──────────────────────────────────
ax2 = axes[1]
residuals = y_test.values - y_pred
ax2.hist(residuals, bins=60, color="#7C3AED", edgecolor="none", alpha=0.8)
ax2.axvline(0, color="#DC2626", linewidth=1.8, linestyle="--", label="Zero residual")
ax2.set_xlabel("Residual (Actual − Predicted, $100k)", fontsize=11)
ax2.set_ylabel("Frequency", fontsize=11)
ax2.set_title("Residuals Distribution (Full 8-feature Model)", fontsize=12)
ax2.legend(fontsize=9)
ax2.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("regression_plot.png", dpi=130)
plt.close()
print("[INFO] Plot saved → regression_plot.png")

print("\n[DONE] model.py finished.  Now run:  streamlit run app.py\n")

