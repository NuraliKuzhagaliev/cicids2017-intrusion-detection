"""Paths, constants and the seeds used everywhere in the project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_ZIP = ROOT / "data" / "raw" / "GeneratedLabelledFlows.zip"
PARQUET_DIR = ROOT / "data" / "interim"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"

ZIP_URL = "https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/csvs/GeneratedLabelledFlows.zip"
ZIP_SHA256 = "7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a"

SEEDS = (42, 1024, 2026)
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
MAX_VAL_FPR = 0.01  # alert budget used when the operating threshold is chosen
