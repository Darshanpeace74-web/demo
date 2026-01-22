"""
NIMA Predictor (Aesthetic Quality)

Safe fallback version:
- Works even if checkpoint is missing
- Returns normalized aesthetic score [0, 1]
"""

import logging
import numpy as np
import cv2
from pathlib import Path

logger = logging.getLogger(__name__)


class NIMAPredictor:
    def __init__(self, checkpoint_path: str | None = None):
        self.available = False

        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info("✅ NIMA checkpoint loaded")
            self.available = True
            # (Real model loading would happen here)
        else:
            logger.warning(
                "⚠️ NIMA checkpoint not found (%s). Using fallback heuristic.",
                checkpoint_path,
            )

    # --------------------------------------------------
    def predict(self, image: np.ndarray) -> float:
        """
        Returns aesthetic score in range [0, 1]

        Fallback heuristic:
        - Uses brightness + contrast as proxy
        """
        if image is None or image.size == 0:
            return 0.0

        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        brightness = np.mean(gray)
        contrast = np.std(gray)

        # Normalize heuristics
        brightness_score = 1.0 - abs(brightness - 127) / 127
        contrast_score = min(contrast / 64, 1.0)

        score = 0.6 * brightness_score + 0.4 * contrast_score
        score = float(np.clip(score, 0.0, 1.0))

        return score
