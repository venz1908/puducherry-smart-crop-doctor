import cv2
import numpy as np
from PIL import Image
from src.config import IMAGE_SIZE

def prepare_image(image):
    rgb = image.convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(rgb, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    # MobileNetV2 expects pixels scaled to [-1, 1].
    return arr / 127.5 - 1.0

def estimate_severity(image):
    rgb = np.asarray(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)

    # Broad experimental symptom-colour mask. It is not disease-specific.
    yellow = (h >= 15) & (h <= 40) & (s >= 45) & (v >= 70)
    brown = (h >= 5) & (h <= 25) & (s >= 45) & (v >= 35) & (v <= 190)
    dark = (v <= 65) & (s >= 35)
    mask = (yellow | brown | dark).astype(np.uint8) * 255

    # Remove isolated pixel noise.
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    total = mask.size
    percent = float(np.count_nonzero(mask) / total * 100.0)

    if percent < 5:
        level = "Low"
    elif percent < 20:
        level = "Moderate"
    else:
        level = "Severe"
    return {"mask": mask, "affected_percent": percent, "level": level}

def make_overlay(image, mask):
    rgb = np.asarray(image.convert("RGB")).copy()
    tint = np.zeros_like(rgb)
    tint[:, :, 0] = 255
    m = mask > 0
    rgb[m] = (0.55 * rgb[m] + 0.45 * tint[m]).astype(np.uint8)
    return Image.fromarray(rgb)
