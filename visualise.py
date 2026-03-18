"""
visualise.py
────────────
Produces all required figures for the project:

  Fig 1 — Time-series: CO₂, CH₄, N₂O vs temperature anomaly
  Fig 2 — Feature importance bar chart (composite + per-model)
  Fig 3 — Scatter / regression plots for top 4 features
  Fig 4 — Model predictions vs actual temperature (all three models)
  Fig 5 — Human-driven vs natural factors comparison
  Fig 6 — Correlation heatmap of all features
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

FIGURE_DIR = "/home/claude/climate_project/figures"
OUTPUT_DIR = "/home/claude/climate_project/outputs"
os.makedirs(FIGURE_DIR, exist_ok=True)

# Consistent colour palette
C_TEMP  = "#d62728"   # red   — temperature
C_CO2   = "#1f77b4"   # blue  — CO₂
C_CH4   = "#ff7f0e"   # orange — CH₄
C_N2O   = "#2ca02c"   # green — N₂O
C_TSI   = "#9467bd"   # purple — solar
C_HUMAN = "#d62728"
C_NATUR = "#1f77b4"


# ──────────────────────────────────────────────────────────────────────────────
# FIG 1 — GHG time-series vs temperature
# ──────────────────────────────────────────────────────────────────────────────

def fig_timeseries(df):
    fig, axes = plt.subplots(4, 1, figsize=(13, 14), sharex=True)
    fig.suptitle(
        "Fig 1 — Greenhouse Gas Concentrations and Global Temperature Anomaly\n"
        "(1960–2023; Sources: NOAA GML, NASA GISS)",
        fontsize=13, y=0.995
    )

    ax = axes[0]
    ax.plot(df["date"], df["temp_anomaly_c"], color=C_TEMP, linewidth=1.2)
    ax.fill_between(df["date"], 0, df["temp_anomaly_c"],
                    where=df["temp_anomaly_c"] > 0, alpha=0.25, color=C_TEMP)
    ax.fill_between(df["date"], 0, df["temp_anomaly_c"],
                    where=df["temp_anomaly_c"] <= 0, alpha=0.25, color="steelblue")
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax.set_ylabel("Temp Anomaly (°C)", fontsize=9)
    ax.set_title("Global Temperature Anomaly (°C, rel. to 1951–1980 mean)", fontsize=10)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(df["date"], df["co2_ppm"], color=C_CO2, linewidth=1.1)
    ax.set_ylabel("CO₂ (ppm)", fontsize=9)
    ax.set_title("Atmospheric CO₂ Concentration (NOAA Mauna Loa)", fontsize=10)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(df["date"], df["ch4_ppb"], color=C_CH4, linewidth=1.1)
    ax.set_ylabel("CH₄ (ppb)", fontsize=9)
    ax.set_title("Atmospheric CH₄ Concentration (NOAA Global Network)", fontsize=10)
    ax.grid(True, alpha=0.3)

    ax = axes[3]
    ax.plot(df["date"], df["n2o_ppb"], color=C_N2O, linewidth=1.1)
    ax.set_ylabel("N₂O (ppb)", fontsize=9)
    ax.set_title("Atmospheric N₂O Concentration (NOAA Global Network)", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Year", fontsize=10)

    fig.tight_layout(rect=[0, 0, 1, 0.993])
    path = f"{FIGURE_DIR}/fig1_timeseries_ghg_temp.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# FIG 2 — Feature importance bar charts
# ──────────────────────────────────────────────────────────────────────────────

def fig_feature_importance(importance_df):
    top = importance_df.head(12).copy()
    features = top["feature"].tolist()[::-1]

    fig, axes = plt.subplots(1, 3, figsize=(16, 7))
    fig.suptitle("Fig 2 — Feature Importance Rankings Across Three Models\n"
                 "(Standardised so all bars are comparable within each model)",
                 fontsize=13)

    panels = [
        ("Linear Regression\n(|Standardised Coef|)", "lr_norm",   "#1f77b4"),
        ("Random Forest\n(Impurity Reduction)",       "rf_norm",   "#ff7f0e"),
        ("Gradient Boosting\n(Split Gain)",            "gb_norm",   "#2ca02c"),
    ]

    for ax, (title, col, color) in zip(axes, panels):
        vals = top.set_index("feature")[col].reindex(features).tolist()
        bars = ax.barh(features, vals, color=color, alpha=0.85, edgecolor="white")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Normalised Importance", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, axis="x", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=7)

    fig.tight_layout()
    path = f"{FIGURE_DIR}/fig2_feature_importance.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# FIG 3 — Scatter plots for top 4 features vs temperature
# ──────────────────────────────────────────────────────────────────────────────

def fig_scatter_top_features(df, importance_df):
    # Use physically interpretable top features (excluding derived forms)
    physical_priority = [
        "co2_ppm", "ch4_ppb", "n2o_ppb", "tsi_wm2",
        "volcanic_aod", "enso_index", "co2_emissions_gt", "time_since_1960",
    ]
    top4 = [f for f in physical_priority if f in df.columns][:4]
    labels = {
        "co2_ppm": "CO₂ (ppm)",
        "ch4_ppb": "CH₄ (ppb)",
        "n2o_ppb": "N₂O (ppb)",
        "tsi_wm2": "Solar Irradiance (W/m²)",
        "volcanic_aod": "Volcanic AOD",
        "enso_index": "ENSO Index",
        "co2_emissions_gt": "CO₂ Emissions (Gt)",
        "time_since_1960": "Time since 1960 (months)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Fig 3 — Scatter Plots: Top Climate Drivers vs Temperature Anomaly",
                 fontsize=13)

    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(df)))
    # Colour by decade for temporal context
    decade_color = ((df["year"] - 1960) / 64.0).to_numpy()
    sc_colors = plt.cm.RdYlBu_r(decade_color)

    for ax, feat in zip(axes.flat, top4):
        x = df[feat].to_numpy()
        y = df["temp_anomaly_c"].to_numpy()

        sc = ax.scatter(x, y, c=sc_colors, s=8, alpha=0.6)

        # OLS trendline
        m, b = np.polyfit(x, y, 1)
        xline = np.linspace(x.min(), x.max(), 200)
        ax.plot(xline, m * xline + b, color="black", linewidth=1.5,
                linestyle="--", label=f"slope={m:.4f}")

        # Correlation
        r = float(np.corrcoef(x, y)[0, 1])
        ax.set_title(f"{labels.get(feat, feat)}  (r = {r:.3f})", fontsize=10)
        ax.set_xlabel(labels.get(feat, feat), fontsize=9)
        ax.set_ylabel("Temp Anomaly (°C)", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)

    # Shared colourbar for year
    sm = plt.cm.ScalarMappable(cmap="RdYlBu_r",
                               norm=plt.Normalize(vmin=1960, vmax=2023))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, shrink=0.6, aspect=30, pad=0.03)
    cbar.set_label("Year", fontsize=9)

    fig.tight_layout(rect=[0, 0, 0.93, 1])
    path = f"{FIGURE_DIR}/fig3_scatter_top_features.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# FIG 4 — Model predictions vs actual
# ──────────────────────────────────────────────────────────────────────────────

def fig_predictions(test_df, lr_preds, rf_preds, gb_preds):
    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True)
    fig.suptitle("Fig 4 — Model Predictions vs Actual Temperature Anomaly (Test Set)",
                 fontsize=13)

    actual = test_df["temp_anomaly_c"].to_numpy()
    dates  = test_df["date"]

    pairs = [
        ("Linear Regression", lr_preds, "#1f77b4"),
        ("Random Forest",     rf_preds, "#ff7f0e"),
        ("Gradient Boosting", gb_preds, "#2ca02c"),
    ]

    for ax, (name, preds, color) in zip(axes, pairs):
        ax.plot(dates, actual, color=C_TEMP, linewidth=1.5,
                label="Actual", zorder=3)
        ax.plot(dates, preds, color=color, linewidth=1.2,
                linestyle="--", label=name, alpha=0.9, zorder=2)

        r2 = float(1 - np.sum((actual - preds)**2) / np.sum((actual - actual.mean())**2))
        rmse = float(np.sqrt(np.mean((actual - preds)**2)))
        ax.set_title(f"{name}  |  RMSE = {rmse:.3f}°C  R² = {r2:.3f}", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylabel("Temp Anomaly (°C)", fontsize=9)

    axes[-1].set_xlabel("Year", fontsize=10)
    fig.tight_layout()
    path = f"{FIGURE_DIR}/fig4_model_predictions.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# FIG 5 — Human-driven vs natural factors
# ──────────────────────────────────────────────────────────────────────────────

def fig_human_vs_natural(importance_df):
    human_features = {
        "co2_ppm", "ch4_ppb", "n2o_ppb",
        "co2_emissions_gt", "co2_emissions_cumsum",
        "primary_energy_ej", "co2_sq", "log_co2",
        "co2_ma12", "ch4_ma12", "co2_growth_rate", "ch4_growth_rate",
        "n2o_growth_rate", "time_since_1960",
    }
    natural_features = {"tsi_wm2", "volcanic_aod", "enso_index", "enso_ma3"}

    df = importance_df.copy()
    df["category"] = df["feature"].apply(
        lambda f: "Human-Driven" if f in human_features
        else ("Natural" if f in natural_features else "Other")
    )

    # Sum composite scores by category
    cat_sum = df.groupby("category")["composite_score"].sum().reset_index()
    cat_sum["pct"] = cat_sum["composite_score"] / cat_sum["composite_score"].sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("Fig 5 — Human-Driven vs Natural Factors in Temperature Prediction",
                 fontsize=13)

    # Left: pie chart
    ax = axes[0]
    cat_colors_map = {"Human-Driven": C_HUMAN, "Natural": C_NATUR, "Other": "grey"}
    pie_colors = [cat_colors_map.get(c, "grey") for c in cat_sum["category"]]
    wedges, texts, autotexts = ax.pie(
        cat_sum["pct"], labels=cat_sum["category"],
        colors=pie_colors, autopct="%1.1f%%",
        startangle=90, pctdistance=0.75
    )
    for at in autotexts:
        at.set_fontsize(11)
    ax.set_title("Composite Importance: Human vs Natural", fontsize=11)

    # Right: per-feature bar coloured by category
    ax = axes[1]
    plot_df = df[df["category"] != "Other"].copy()
    plot_df = plot_df.sort_values("composite_score", ascending=True)
    bar_colors = [cat_colors_map[c] for c in plot_df["category"]]

    bars = ax.barh(plot_df["feature"], plot_df["composite_score"],
                   color=bar_colors, edgecolor="white", alpha=0.85)
    legend_handles = [
        Line2D([0], [0], color=C_HUMAN, lw=6, label="Human-Driven"),
        Line2D([0], [0], color=C_NATUR, lw=6, label="Natural"),
    ]
    ax.legend(handles=legend_handles, fontsize=10)
    ax.set_xlabel("Composite Importance Score", fontsize=10)
    ax.set_title("Feature Importance by Driver Category", fontsize=11)
    ax.grid(True, axis="x", alpha=0.3)
    ax.tick_params(labelsize=8)

    fig.tight_layout()
    path = f"{FIGURE_DIR}/fig5_human_vs_natural.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# FIG 6 — Correlation heatmap
# ──────────────────────────────────────────────────────────────────────────────

def fig_correlation_heatmap(df):
    display_cols = [
        "temp_anomaly_c", "co2_ppm", "ch4_ppb", "n2o_ppb",
        "tsi_wm2", "volcanic_aod", "enso_index",
        "co2_emissions_gt", "primary_energy_ej",
        "time_since_1960", "co2_growth_rate",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    corr = df[display_cols].corr()

    col_labels = {
        "temp_anomaly_c": "Temp Anomaly",
        "co2_ppm": "CO₂",
        "ch4_ppb": "CH₄",
        "n2o_ppb": "N₂O",
        "tsi_wm2": "Solar (TSI)",
        "volcanic_aod": "Volcanic AOD",
        "enso_index": "ENSO",
        "co2_emissions_gt": "CO₂ Emissions",
        "primary_energy_ej": "Energy Use",
        "time_since_1960": "Time",
        "co2_growth_rate": "CO₂ Growth",
    }

    labels = [col_labels.get(c, c) for c in display_cols]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")

    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(v) > 0.6 else "black")

    ax.set_title("Fig 6 — Pearson Correlation Matrix of Climate Variables",
                 fontsize=12, pad=12)
    fig.tight_layout()
    path = f"{FIGURE_DIR}/fig6_correlation_heatmap.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def run_all_figures(results):
    print("\n=== Generating Figures ===")
    df         = results["df"]
    test       = results["test"]
    importance = results["importance"]
    lr_preds   = results["lr"][2]
    rf_preds   = results["rf"][1]
    gb_preds   = results["gb"][1]

    fig_timeseries(df)
    fig_feature_importance(importance)
    fig_scatter_top_features(df, importance)
    fig_predictions(test, lr_preds, rf_preds, gb_preds)
    fig_human_vs_natural(importance)
    fig_correlation_heatmap(df)
    print("  All figures saved.")


if __name__ == "__main__":
    from model import run_all_models
    results = run_all_models()
    run_all_figures(results)
