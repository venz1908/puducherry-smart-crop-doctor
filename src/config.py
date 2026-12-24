from pathlib import Path

APP_NAME = "Puducherry Smart Crop Doctor"
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "puducherry_agriculture.csv"
MODEL_PATH = BASE_DIR / "models" / "mobilenetv2_crop_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"
IMAGE_SIZE = (224, 224)
