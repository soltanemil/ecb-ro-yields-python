"""Paths used across the project.

All paths are relative to the project folder. The raw data files go in data/raw.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"    # public downloads, see src/downloads.py
FIGURES_DIR = PROJECT_ROOT / "figures"
TABLES_DIR = PROJECT_ROOT / "tables"

BNR_XLSX = RAW_DIR / "titluri_de_stat_ro.xlsx"
EAMPD_XLSX = RAW_DIR / "ECB_surprise_shocks.xlsx"
JK_CSV = RAW_DIR / "jk_shocks_official.csv"
ROBOR_XLSX = RAW_DIR / "robid_robor_daily.xlsx"     # BNR interactive database, ROBID - ROBOR, daily
FX_XLSX = RAW_DIR / "bnr_fx_daily.xlsx"             # BNR interactive database, exchange rate, daily

for _d in (PROCESSED_DIR, EXTERNAL_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)
