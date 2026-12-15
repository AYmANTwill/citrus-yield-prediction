"""Paths, keys and agronomic calendar used across the pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
SUBMISSIONS_DIR = ROOT / "submissions"

TARGET = "Tonnage (Kg)"
SEED = 42

# A plot is identified by its site, plot number and variety. CodeTracabilite is NOT a key:
# one traceability code can group several plots (organiser's cleaning note).
KEY = ["site", "parcel", "variety"]

IRRIGATION_FILES = [f"Irrigation{s}.csv" for s in ("", "_2", "_3", "_4", "_5")]
CLIMATE_FILE = "BD_Climat_Domaines.xlsx"

# Fruit harvested in campaign Y/Y+1 (October Y to September Y+1) flowered and grew during
# March-September of year Y. Inputs and weather of that window drive the harvest.
GROWTH_MONTHS = [3, 4, 5, 6, 7, 8, 9]

# Point corrections published by the organisers (cleaning guide).
IRRIGATION_FIXES = [("20106", "2021-08-23", 297.0)]
NPK_FIXES = [
    ("15010", "2024-09-30", "K", 215.0),
    ("30040", "2025-02-28", "P", 300.0),
    ("30030", "2025-03-01", "P", 596.0),
    ("30080", "2025-02-27", "P", 596.0),
]
