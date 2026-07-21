from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "vnstock.db"

# VN30 constituents (as of early 2026). Update quarterly if you care about
# realism; for a student project it's fine to treat this list as fixed.
VN30 = [
    "ACB", "BCM", "BID", "BVH", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG",
    "MBB", "MSN", "MWG", "PLX", "POW", "SAB", "SHB", "SSB", "SSI", "STB",
    "TCB", "TPB", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB", "VRE",
]

START_DATE = "2018-01-01"
END_DATE = None  # None = today

# Prediction target
FORECAST_HORIZON_DAYS = 5

# Walk-forward config
TRAIN_YEARS = 3
TEST_MONTHS = 6
# Skip early folds where the market was different (COVID crash, etc). Set to None to keep all folds.
WFV_MIN_TEST_START = "2022-01-01"

DATA_DIR.mkdir(parents=True, exist_ok=True)
