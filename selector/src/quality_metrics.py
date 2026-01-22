import cv2
import numpy as np


# --------------------------------------------------
# SHARPNESS (Laplacian variance)
# --------------------------------------------------
def calculate_sharpness(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# --------------------------------------------------
# CONTRAST (standard deviation of grayscale)
# --------------------------------------------------
def calculate_contrast(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(gray.std())


# --------------------------------------------------
# BRIGHTNESS (mean grayscale + histogram spread)
# --------------------------------------------------
def calculate_brightness(image: np.ndarray):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    std = float(gray.std())
    return mean, std


# --------------------------------------------------
# WHITE BALANCE (channel variance ratio)
# --------------------------------------------------
def assess_white_balance(image: np.ndarray) -> float:
    b, g, r = cv2.split(image.astype(np.float32))

    mean_b = np.mean(b)
    mean_g = np.mean(g)
    mean_r = np.mean(r)

    diff = abs(mean_r - mean_g) + abs(mean_g - mean_b) + abs(mean_r - mean_b)

    # Normalize: lower difference = better balance
    score = 1.0 - min(diff / 255.0, 1.0)
    return float(np.clip(score, 0.0, 1.0))


__all__ = [
    "calculate_sharpness",
    "calculate_contrast",
    "calculate_brightness",
    "assess_white_balance",
]
