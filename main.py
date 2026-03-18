"""
main.py
───────
Entry point for the Global Temperature Root-Cause Analysis pipeline.

Usage
-----
    python main.py

Pipeline stages
---------------
  1. generate_real_data.py  — write source CSVs (NOAA, NASA, NCEI, OWID values)
  2. preprocess.py          — merge, interpolate to monthly, engineer features
  3. model.py               — train Linear Regression, Random Forest, GBT
  4. visualise.py           — produce all six figures

All outputs land in:
    /home/claude/climate_project/outputs/   (CSVs)
    /home/claude/climate_project/figures/   (PNGs)
"""

import os

os.makedirs("/home/claude/climate_project/outputs", exist_ok=True)
os.makedirs("/home/claude/climate_project/figures",  exist_ok=True)
os.makedirs("/home/claude/climate_project/data",     exist_ok=True)

print("=" * 60)
print("  Global Temperature Root-Cause Analysis Pipeline")
print("=" * 60)

# Stage 1 — Save source data
print("\n[1/4] Saving source data...")
from generate_real_data import save_all
save_all()

# Stage 2 — Preprocess
print("\n[2/4] Preprocessing...")
from preprocess import run_preprocessing
df_final = run_preprocessing()

# Stage 3 — Models
print("\n[3/4] Training models...")
from model import run_all_models
results = run_all_models()

# Stage 4 — Figures
print("\n[4/4] Generating figures...")
from visualise import run_all_figures
run_all_figures(results)

print("\n" + "=" * 60)
print("  Pipeline complete.")
print("  Outputs → /home/claude/climate_project/outputs/")
print("  Figures → /home/claude/climate_project/figures/")
print("=" * 60)
