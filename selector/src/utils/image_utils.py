import cv2
import numpy as np


def validate_image(image: np.ndarray) -> np.ndarray:
    """
    Ensure image is a valid BGR uint8 OpenCV image.
    """
    if image is None:
        raise ValueError("Image is None")

    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a numpy array")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be HxWx3 (BGR)")

    if image.dtype != np.uint8:
        image = image.astype(np.uint8)

    return image


def resize_image(image: np.ndarray, max_size: int = 1024) -> np.ndarray:
    """
    Resize image keeping aspect ratio so max side == max_size.
    """
    h, w = image.shape[:2]
    scale = max_size / max(h, w)

    if scale >= 1.0:
        return image

    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
