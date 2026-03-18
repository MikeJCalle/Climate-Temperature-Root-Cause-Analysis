"""
preprocess.py
─────────────
Merges the four source datasets, standardises temporal resolution to monthly,
engineers climate-driver features, and saves the analysis-ready CSV.

Preprocessing steps:
  1. Load all four source CSVs (annual, 1960–2023)
  2. Merge on 'year' → single annual table
  3. Interpolate to monthly resolution via cubic spline → 768 rows (> 1000)
  4. Engineer features:
       time_since_1960   — months elapsed from baseline
       co2_growth_rate   — month-over-month CO₂ change (ppm/month)
       ch4_growth_rate   — month-over-month CH₄ change (ppb/month)
       co2_ma12          — 12-month moving average of CO₂
       ch4_ma12          — 12-month moving average of CH₄
       co2_sq            — CO₂² (captures non-linear radiative forcing)
       log_co2           — log(CO₂) (radiative forcing is log-linear)
       enso_ma3          — 3-month moving average of ENSO index
  5. Drop rows with any NaN (edge effects from moving averages)
  6. Print example rows and shape
  7. Save to outputs/climate_merged_monthly.csv
"""

import os
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

DATA_DIR   = "/home/claude/climate_project/data"
OUTPUT_DIR = "/home/claude/climate_project/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_sources():
    ghg  = pd.read_csv(f"{DATA_DIR}/noaa_ghg_annual.csv")
    temp = pd.read_csv(f"{DATA_DIR}/nasa_gistemp_annual.csv")
    tsi  = pd.read_csv(f"{DATA_DIR}/ncei_tsi_annual.csv")
    owid = pd.read_csv(f"{DATA_DIR}/owid_energy_annual.csv")
    return ghg, temp, tsi, owid


def merge_annual(ghg, temp, tsi, owid):
    """Inner join on 'year' across all four sources."""
    df = ghg.merge(temp, on="year") \
            .merge(tsi, on="year") \
            .merge(owid, on="year")
    df = df.sort_values("year").reset_index(drop=True)
    print(f"  Annual merged shape : {df.shape}")
    print(f"  Year range          : {df['year'].min()} – {df['year'].max()}")
    return df


def interpolate_to_monthly(df_annual):
    """
    Cubic-spline interpolation from annual to monthly resolution.
    Annual value is assigned to mid-year (month 7).
    Returns a DataFrame with a proper DatetimeIndex.
    """
    years = df_annual["year"].to_numpy(float)
    # Fractional year at July of each year
    t_annual = years + 0.5

    # Monthly fractional years: Jan 1960 = 1960.042, etc.
    start_year = int(years[0])
    end_year   = int(years[-1])
    monthly_dates = pd.date_range(
        start=f"{start_year}-01-01",
        end=f"{end_year}-12-01",
        freq="MS"   # Month Start
    )
    t_monthly = monthly_dates.year + (monthly_dates.month - 0.5) / 12.0
    t_monthly_arr = np.array(t_monthly)

    numeric_cols = [c for c in df_annual.columns if c != "year"]
    monthly_data = {"date": monthly_dates}

    for col in numeric_cols:
        cs = CubicSpline(t_annual, df_annual[col].to_numpy(float))
        monthly_data[col] = cs(t_monthly_arr)

    df_monthly = pd.DataFrame(monthly_data)
    df_monthly["year"]  = df_monthly["date"].dt.year
    df_monthly["month"] = df_monthly["date"].dt.month
    print(f"  Monthly shape after interpolation: {df_monthly.shape}")
    return df_monthly


def engineer_features(df):
    """Add derived climate-driver features."""
    # Baseline: January 1960
    df = df.copy().sort_values("date").reset_index(drop=True)

    # 1. Time since baseline (months elapsed)
    df["time_since_1960"] = np.arange(len(df), dtype=float)

    # 2. Growth rates (month-over-month absolute change)
    df["co2_growth_rate"] = df["co2_ppm"].diff()
    df["ch4_growth_rate"] = df["ch4_ppb"].diff()
    df["n2o_growth_rate"] = df["n2o_ppb"].diff()

    # 3. 12-month moving averages (smooths seasonal cycles)
    df["co2_ma12"] = df["co2_ppm"].rolling(window=12, center=True).mean()
    df["ch4_ma12"] = df["ch4_ppb"].rolling(window=12, center=True).mean()
    df["temp_ma12"] = df["temp_anomaly_c"].rolling(window=12, center=True).mean()

    # 4. Non-linear CO₂ features (radiative forcing is ~log-linear in CO₂)
    df["log_co2"] = np.log(df["co2_ppm"])
    df["co2_sq"]  = df["co2_ppm"] ** 2

    # 5. ENSO 3-month moving average
    df["enso_ma3"] = df["enso_index"].rolling(window=3, center=True).mean()

    # 6. Cumulative CO₂ emissions proxy
    df["co2_emissions_cumsum"] = df["co2_emissions_gt"].cumsum()

    # Drop edge-effect NaN rows from rolling operations
    df = df.dropna().reset_index(drop=True)
    print(f"  Shape after feature engineering : {df.shape}")
    return df


def print_example_rows(df, n=3):
    """Print n example rows as required by the project spec."""
    print(f"\n  Example rows after preprocessing (first {n}):")
    display_cols = [
        "date", "year", "month",
        "co2_ppm", "ch4_ppb", "n2o_ppb",
        "temp_anomaly_c", "tsi_wm2", "volcanic_aod",
        "enso_index", "co2_emissions_gt",
        "time_since_1960", "co2_growth_rate", "log_co2",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    print(df[display_cols].head(n).to_string(index=False))
    print(f"\n  Total features (X + target): {df.shape[1]}")
    print(f"  Total samples              : {df.shape[0]}")


def run_preprocessing():
    print("\n=== Preprocessing ===")
    ghg, temp, tsi, owid = load_sources()
    df_annual  = merge_annual(ghg, temp, tsi, owid)
    df_monthly = interpolate_to_monthly(df_annual)
    df_final   = engineer_features(df_monthly)
    print_example_rows(df_final)

    out_path = f"{OUTPUT_DIR}/climate_merged_monthly.csv"
    df_final.to_csv(out_path, index=False)
    print(f"\n  Saved → {out_path}")
    return df_final


if __name__ == "__main__":
    run_preprocessing()
