"""Single source of truth for data locations.

Set HYDROLENS_DATA to point somewhere else (e.g. /content/drive/MyDrive/hydrolens/data on Colab).
"""
import os
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("HYDROLENS_DATA", ML_DIR / "data")).resolve()
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RUNS_DIR = ML_DIR / "runs"

UIEB_RAW = RAW_DIR / "uieb" / "raw-890"
UIEB_REF = RAW_DIR / "uieb" / "reference-890"
EUVP_PAIRED = RAW_DIR / "euvp" / "EUVP" / "Paired"
URPC_DIR = RAW_DIR / "urpc2020"

UIEB_SPLIT_FILE = PROCESSED_DIR / "uieb_split.json"
EUVP_PAIRS_FILE = PROCESSED_DIR / "euvp_pairs.json"
URPC_YAML = PROCESSED_DIR / "urpc2020.yaml"

SPECIES = ("holothurian", "echinus", "scallop", "starfish")
