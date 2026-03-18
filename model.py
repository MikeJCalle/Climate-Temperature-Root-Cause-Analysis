"""
model.py
────────
Trains three regression models on the merged monthly climate dataset and
ranks feature importance to identify root causes of temperature change.

Models
------
  1. Linear Regression       — interpretable standardised coefficients
  2. Random Forest Regressor — ensemble tree-based feature importance
  3. Gradient Boosted Trees  — highest predictive accuracy; SHAP-style importance

Target variable : temp_anomaly_c  (NASA GISS global temperature anomaly, °C)
Train / Test    : 70% / 30% (chronological split — no data leakage)

Outputs
-------
  outputs/model_metrics.csv
  outputs/feature_importance_all.csv
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance

OUTPUT_DIR = "/home/claude/climate_project/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Features used for modelling (exclude target, date/time index, and
# temp_ma12 which is a smoothed version of the target)
FEATURE_COLS = [
    "co2_ppm",
    "ch4_ppb",
    "n2o_ppb",
    "tsi_wm2",
    "volcanic_aod",
    "enso_index",
    "co2_emissions_gt",
    "primary_energy_ej",
    "time_since_1960",
    "co2_growth_rate",
    "ch4_growth_rate",
    "co2_ma12",
    "ch4_ma12",
    "log_co2",
    "co2_sq",
    "enso_ma3",
    "co2_emissions_cumsum",
]

TARGET_COL = "temp_anomaly_c"


def load_data():
    path = f"{OUTPUT_DIR}/climate_merged_monthly.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def train_test_split_chrono(df, test_frac=0.30):
    """Chronological split — ensures no look-ahead bias."""
    split_idx = int(len(df) * (1 - test_frac))
    train = df.iloc[:split_idx].copy()
    test  = df.iloc[split_idx:].copy()
    print(f"  Train : {len(train)} rows  ({train['date'].min().date()} – "
          f"{train['date'].max().date()})")
    print(f"  Test  : {len(test)} rows  ({test['date'].min().date()} – "
          f"{test['date'].max().date()})")
    return train, test


def prepare_xy(df):
    feats = [c for c in FEATURE_COLS if c in df.columns]
    X = df[feats].to_numpy(dtype=float)
    y = df[TARGET_COL].to_numpy(dtype=float)
    return X, y, feats


def metrics(name, y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    print(f"  {name:30s}  RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}")
    return {"model": name, "rmse": rmse, "mae": mae, "r2": r2}


def run_linear_regression(X_train, y_train, X_test, y_test, feature_names):
    """
    Linear Regression with standardised inputs.
    Standardised coefficients show relative importance across features.
    """
    scaler = StandardScaler()
    Xs_train = scaler.fit_transform(X_train)
    Xs_test  = scaler.transform(X_test)

    lr = LinearRegression()
    lr.fit(Xs_train, y_train)

    y_pred_train = lr.predict(Xs_train)
    y_pred_test  = lr.predict(Xs_test)

    m_train = metrics("Linear Reg (train)", y_train, y_pred_train)
    m_test  = metrics("Linear Reg (test) ", y_test,  y_pred_test)

    # Standardised coefficients as importance
    importance = pd.DataFrame({
        "feature": feature_names,
        "lr_std_coef": lr.coef_,
        "lr_abs_coef": np.abs(lr.coef_),
    }).sort_values("lr_abs_coef", ascending=False)

    return lr, scaler, y_pred_test, importance, [m_train, m_test]


def run_random_forest(X_train, y_train, X_test, y_test, feature_names):
    """Random Forest Regressor — impurity-based feature importance."""
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    y_pred_train = rf.predict(X_train)
    y_pred_test  = rf.predict(X_test)

    m_train = metrics("Random Forest (train)", y_train, y_pred_train)
    m_test  = metrics("Random Forest (test) ", y_test,  y_pred_test)

    importance = pd.DataFrame({
        "feature": feature_names,
        "rf_importance": rf.feature_importances_,
    }).sort_values("rf_importance", ascending=False)

    return rf, y_pred_test, importance, [m_train, m_test]


def run_gradient_boosting(X_train, y_train, X_test, y_test, feature_names):
    """Gradient Boosted Trees — feature importance via split gain."""
    gb = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=42,
    )
    gb.fit(X_train, y_train)

    y_pred_train = gb.predict(X_train)
    y_pred_test  = gb.predict(X_test)

    m_train = metrics("Gradient Boost (train)", y_train, y_pred_train)
    m_test  = metrics("Gradient Boost (test) ", y_test,  y_pred_test)

    importance = pd.DataFrame({
        "feature": feature_names,
        "gb_importance": gb.feature_importances_,
    }).sort_values("gb_importance", ascending=False)

    return gb, y_pred_test, importance, [m_train, m_test]


def combine_importance(lr_imp, rf_imp, gb_imp, feature_names):
    """Merge all three importance measures into a single ranked table."""
    df = pd.DataFrame({"feature": feature_names})
    df = df.merge(lr_imp[["feature", "lr_std_coef", "lr_abs_coef"]], on="feature")
    df = df.merge(rf_imp[["feature", "rf_importance"]], on="feature")
    df = df.merge(gb_imp[["feature", "gb_importance"]], on="feature")

    # Normalise RF and GB to [0,1] for comparability
    df["rf_norm"] = df["rf_importance"] / df["rf_importance"].sum()
    df["gb_norm"] = df["gb_importance"] / df["gb_importance"].sum()
    df["lr_norm"] = df["lr_abs_coef"] / df["lr_abs_coef"].sum()

    # Composite rank: average normalised scores
    df["composite_score"] = (df["rf_norm"] + df["gb_norm"] + df["lr_norm"]) / 3
    df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


def run_all_models():
    print("\n=== Model Training ===")
    df = load_data()
    train, test = train_test_split_chrono(df)

    X_train, y_train, feature_names = prepare_xy(train)
    X_test,  y_test,  _             = prepare_xy(test)

    print(f"\n  Features: {feature_names}")
    print(f"  n_features = {len(feature_names)}\n")

    print("  --- Linear Regression ---")
    lr_model, scaler, lr_preds, lr_imp, lr_metrics = run_linear_regression(
        X_train, y_train, X_test, y_test, feature_names)

    print("\n  --- Random Forest ---")
    rf_model, rf_preds, rf_imp, rf_metrics = run_random_forest(
        X_train, y_train, X_test, y_test, feature_names)

    print("\n  --- Gradient Boosting ---")
    gb_model, gb_preds, gb_imp, gb_metrics = run_gradient_boosting(
        X_train, y_train, X_test, y_test, feature_names)

    # ── Save metrics ──────────────────────────────────────────────
    all_metrics = lr_metrics + rf_metrics + gb_metrics
    metrics_df  = pd.DataFrame(all_metrics)
    metrics_df.to_csv(f"{OUTPUT_DIR}/model_metrics.csv", index=False)
    print(f"\n  Metrics saved → {OUTPUT_DIR}/model_metrics.csv")

    # ── Combined importance ───────────────────────────────────────
    combined = combine_importance(lr_imp, rf_imp, gb_imp, feature_names)
    combined.to_csv(f"{OUTPUT_DIR}/feature_importance_all.csv", index=False)
    print(f"  Importance saved → {OUTPUT_DIR}/feature_importance_all.csv")

    print("\n  === Feature Ranking (Top 10 by composite score) ===")
    print(f"  {'Rank':>4} {'Feature':25s} {'LR|coef|':>10} "
          f"{'RF imp':>10} {'GB imp':>10} {'Composite':>10}")
    print("  " + "-" * 70)
    for _, row in combined.head(10).iterrows():
        print(f"  {row['rank']:>4} {row['feature']:25s} "
              f"{row['lr_abs_coef']:>10.4f} {row['rf_norm']:>10.4f} "
              f"{row['gb_norm']:>10.4f} {row['composite_score']:>10.4f}")

    return {
        "df": df, "train": train, "test": test,
        "feature_names": feature_names,
        "lr": (lr_model, scaler, lr_preds),
        "rf": (rf_model, rf_preds),
        "gb": (gb_model, gb_preds),
        "importance": combined,
        "metrics": metrics_df,
    }


if __name__ == "__main__":
    run_all_models()
