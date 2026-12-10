from pathlib import Path

RANDOM_STATE = 42
DATA_PATH = Path("data/BIED_Smart_Agriculture_Dataset.csv")

TARGET_COL = "crop_health"
NUMERIC_COLS = ["soil_moisture", "temperature"]
REQUIRED_COLS = NUMERIC_COLS + [TARGET_COL]
ALLOWED_LABELS = {"Critical", "Stressed", "Healthy"}

TEST_SIZE = 0.2