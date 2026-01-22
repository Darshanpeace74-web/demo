from pathlib import Path
import cv2
import logging
import numpy as np
from typing import Dict, Any

from .face_analyzer import FaceAnalyzer
from .deep_models.nima_predictor import NIMAPredictor
from .deep_models.score_fusion import fuse_scores

logger = logging.getLogger(__name__)


class PhotoAnalyzer:
    """
    Combines:
    - Face quality (MediaPipe)
    - Aesthetic score (NIMA)
    - Technical quality
    """

    def __init__(self, config: Dict[str, Any] | None = None):
        config = config or {}

        # 🔥 FIX 2 — PhotoAnalyzer keeps its OWN config
        self.min_final_score = config.get("min_final_score", 0.0)

        # 🔥 FaceAnalyzer must NOT receive PhotoAnalyzer config
        self.face_analyzer = FaceAnalyzer()

        self.nima = NIMAPredictor()

        logger.info("📸 PhotoAnalyzer initialized")

    # ==================================================
    def analyze_image(self, image_path: Path) -> Dict[str, Any]:
        image_path = Path(image_path).resolve()

        image = cv2.imread(str(image_path))
        if image is None:
            return self._reject(image_path, "Unreadable image")

        # ---------------- FACE ----------------
        face_result = self.face_analyzer.analyze_face_quality(image)

        if not face_result.face_detected:
            return self._reject(image_path, "No face detected")

        # ---------------- AESTHETIC ----------------
        aesthetic_score = self.nima.predict(image)

        # ---------------- TECHNICAL ----------------
        technical_score = self._technical_score(image)

        # ---------------- FINAL SCORE ----------------
        final_score = fuse_scores(
            face_score=face_result.quality_score,
            aesthetic_score=aesthetic_score,
            technical_score=technical_score,
        )

        if final_score < self.min_final_score:
            return self._reject(image_path, "Below quality threshold")

        return self._accept(
            image_path=image_path,
            final_score=final_score,
            face_result=face_result,
        )

    # ==================================================
    def _technical_score(self, image: np.ndarray) -> float:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        brightness = np.mean(gray)
        brightness_score = max(0.0, 1.0 - abs(brightness - 127) / 127)

        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness_score = min(1.0, sharpness / 300.0)

        return float(0.5 * brightness_score + 0.5 * sharpness_score)

    # ==================================================
    # ACCEPT
    # ==================================================
    def _accept(self, image_path: Path, final_score: float, face_result) -> Dict[str, Any]:
        return {
            # 🔥 ABSOLUTE PATH (FIX 1)
            "file_path": str(image_path.resolve()),

            "file_name": image_path.name,
            "face_detected": True,
            "final_score": float(final_score),

            "face_box": face_result.face_box,
            "yaw": face_result.yaw,
            "pitch": face_result.pitch,
            "roll": face_result.roll,
            "face_size_ratio": face_result.face_size_ratio,
            "eyes_visible": face_result.eyes_visible,

            "rejection_reasons": [],
        }

    # ==================================================
    # REJECT
    # ==================================================
    def _reject(self, image_path: Path, reason: str) -> Dict[str, Any]:
        return {
            "file_path": str(image_path.resolve()),
            "file_name": image_path.name,
            "face_detected": False,
            "final_score": 0.01,
            "rejection_reasons": [reason],
        }
