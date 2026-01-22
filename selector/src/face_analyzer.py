import cv2
import numpy as np
import mediapipe as mp
import logging
from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
import warnings

# ------------------------------------------------------------
# LOGGING / WARNINGS
# ------------------------------------------------------------
logging.getLogger("absl").setLevel(logging.ERROR)
logging.getLogger("mediapipe").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ============================================================
# RESULT STRUCTURE (STABLE & EXTENDABLE)
# ============================================================
@dataclass
class FaceAnalysisResult:
    face_detected: bool = False
    is_valid: bool = False
    quality_score: float = 0.0

    face_size_ratio: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    eyes_visible: bool = False
    sharpness: float = 0.0

    face_box: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    error_message: Optional[str] = None
    
    # Roller coaster enhancements
    eye_openness_left: float = 0.0
    eye_openness_right: float = 0.0
    centering_penalty: float = 0.0
    global_sharpness: float = 0.0


class FaceQualityThreshold(Enum):
    STRICT = "strict"
    BALANCED = "balanced"
    RELAXED = "relaxed"


# ============================================================
# CONFIG
# ============================================================
@dataclass
class FaceConfig:
    min_detection_confidence: float = 0.5
    max_num_faces: int = 1
    static_image_mode: bool = True

    min_face_size_ratio: float = 0.12
    max_yaw_threshold: float = 0.25     # normalized
    max_pitch_threshold: float = 0.25
    max_roll_threshold: float = 0.25
    min_eye_openness: float = 0.015

    min_sharpness: float = 80.0          # 🔥 motion blur gate

    quality_threshold: FaceQualityThreshold = FaceQualityThreshold.BALANCED
    
    # Roller coaster mode settings
    strict_focus_mode: bool = False
    enable_centering_penalty: bool = False
    centering_penalty_weight: float = 0.1
    
    # Robustness
    enable_robust_fallback: bool = True  # Try Detect->Crop->Mesh if valid Mesh fails


# ============================================================
# FACE ANALYZER
# ============================================================
class FaceAnalyzer:
    def __init__(self, config: Optional[Dict] = None):
        self.config = FaceConfig(**(config or {}))

        # Primary: Face Mesh (High Precision)
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=self.config.static_image_mode,
            refine_landmarks=True,
            max_num_faces=self.config.max_num_faces,
            min_detection_confidence=self.config.min_detection_confidence
        )
        
        # Fallback: Face Detection (Robust Finder)
        self.face_detection = mp.solutions.face_detection.FaceDetection(
            model_selection=1,  # 0 near, 1 far
            min_detection_confidence=0.3  # Lower threshold for initial find
        )

        logger.info("✅ FaceAnalyzer initialized (Robust Mode: Enabled)")

    def analyze_face_quality(self, image: np.ndarray) -> FaceAnalysisResult:
        """
        Analyze face in image. 
        If primary mesh fails, attempts robust crop-first strategy.
        """
        if image is None or image.size == 0:
            return FaceAnalysisResult(error_message="Empty image")
            
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # --------------------------------------------------
        # ATTEMPT 1: Standard Face Mesh
        # --------------------------------------------------
        mp_result = self.face_mesh.process(rgb)
        
        if mp_result.multi_face_landmarks:
            # Success - Process normally
            return self._process_landmarks(
                mp_result.multi_face_landmarks[0].landmark, 
                image, 
                is_crop=False
            )
            
        # --------------------------------------------------
        # ATTEMPT 2: Robust Fallback (Detect -> Crop -> Mesh)
        # --------------------------------------------------
        if self.config.enable_robust_fallback:
            return self._analyze_robust(image, rgb)
            
        return FaceAnalysisResult(error_message="No face detected")

    def _analyze_robust(self, image: np.ndarray, rgb: np.ndarray) -> FaceAnalysisResult:
        """Fallback: Detect face, crop, upscale, then mesh."""
        h, w = image.shape[:2]
        det_results = self.face_detection.process(rgb)
        
        if not det_results.detections:
            return FaceAnalysisResult(error_message="No face detected (Robust)")
            
        # Get best detection
        detection = max(det_results.detections, key=lambda d: d.score[0])
        bbox = detection.location_data.relative_bounding_box
        
        # Convert to pixels
        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        box_w = int(bbox.width * w)
        box_h = int(bbox.height * h)
        
        # Add padding (50%) to ensure chin/forehead visibility
        pad_x = int(box_w * 0.5)
        pad_y = int(box_h * 0.5)
        
        crop_x1 = max(0, x - pad_x)
        crop_y1 = max(0, y - pad_y)
        crop_x2 = min(w, x + box_w + pad_x)
        crop_y2 = min(h, y + box_h + pad_y)
        
        crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop.size == 0:
            return FaceAnalysisResult(error_message="Invalid crop")
            
        # Upscale if small (helps FaceMesh)
        scale_factor = 1.0
        if crop.shape[0] < 256:
            scale_factor = 256 / crop.shape[0]
            crop = cv2.resize(crop, None, fx=scale_factor, fy=scale_factor)
            
        # Run Face Mesh on CROP
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_mesh = self.face_mesh.process(crop_rgb)
        
        if not crop_mesh.multi_face_landmarks:
             return FaceAnalysisResult(error_message="Face detected but biometric mesh failed")
             
        # Process landmarks on CROP
        result = self._process_landmarks(
            crop_mesh.multi_face_landmarks[0].landmark,
            crop,
            is_crop=True
        )
        
        # --------------------------------------------------
        # CORRECT COORDINATES TO GLOBAL SPACE
        # --------------------------------------------------
        if result.face_detected:
            # Restore original face box (from detection, not mesh crop)
            # We trust the detector for 'where is the face' in global context
            result.face_box = (x, y, box_w, box_h)
            
            # Recalculate size ratio in ORIGINAL image context
            result.face_size_ratio = (box_w * box_h) / (w * h)
            
            # Recalculate centering penalty in ORIGINAL image context
            if self.config.enable_centering_penalty:
                cx, cy = x + box_w/2, y + box_h/2
                diagonal = np.sqrt(w**2 + h**2)
                dist = np.sqrt((cx - w/2)**2 + (cy - h/2)**2)
                result.centering_penalty = float(dist / diagonal)
                
            # Note: Sharpness is calculated on the CROP, which is actually BETTER
            # because it reflects the facial detail we have, not background.
            # However, if we upscaled, sharpness might be artificially low/soft?
            # Actually, Laplacian on upscaled image is usually okay, but let's trust it.
            
        return result

    def _process_landmarks(self, lm, image: np.ndarray, is_crop: bool) -> FaceAnalysisResult:
        """Internal helper to compute metrics from landmarks."""
        result = FaceAnalysisResult()
        h, w = image.shape[:2]
        result.face_detected = True

        # --------------------------------------------------
        # FACE SIZE & BOX
        # --------------------------------------------------
        xs = np.array([p.x for p in lm]) * w
        ys = np.array([p.y for p in lm]) * h

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())

        face_w = max(1, x_max - x_min)
        face_h = max(1, y_max - y_min)

        result.face_box = (x_min, y_min, face_w, face_h)
        result.face_size_ratio = (face_w * face_h) / float(w * h)

        if not is_crop and result.face_size_ratio < self.config.min_face_size_ratio:
            result.error_message = f"Face too small ({result.face_size_ratio:.3f} < {self.config.min_face_size_ratio})"
            # Continue anyway to allow inspection, or return? 
            # Original logic returned. Let's return to be safe, unless it's robust mode?
            # No, if explicit size check fails, we fail.
            return result

        # --------------------------------------------------
        # MOTION BLUR CHECK
        # --------------------------------------------------
        face_crop = image[max(0, y_min):y_min + face_h, max(0, x_min):x_min + face_w]
        if face_crop.size > 0:
            gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            result.sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        else:
            result.sharpness = 0.0

        if result.sharpness < self.config.min_sharpness:
            result.error_message = f"Motion blur ({result.sharpness:.1f} < {self.config.min_sharpness})"
            result.quality_score = 0.1
            return result

        # --------------------------------------------------
        # POSE ESTIMATION
        # --------------------------------------------------
        nose = np.array([lm[1].x * w, lm[1].y * h])
        left_eye = np.array([lm[33].x * w, lm[33].y * h])
        right_eye = np.array([lm[263].x * w, lm[263].y * h])
        mouth = np.array([lm[13].x * w, lm[13].y * h])
        eye_center = (left_eye + right_eye) / 2

        result.yaw = (nose[0] - eye_center[0]) / face_w
        result.pitch = (nose[1] - mouth[1]) / face_h
        result.roll = (left_eye[1] - right_eye[1]) / face_h

        if abs(result.yaw) > self.config.max_yaw_threshold:
            result.error_message = "Face turned sideways"
            return result
        if abs(result.pitch) > self.config.max_pitch_threshold:
            result.error_message = "Face tilted"
            return result
        if abs(result.roll) > self.config.max_roll_threshold:
            result.error_message = "Face roll tilt"
            return result

        # --------------------------------------------------
        # EYES
        # --------------------------------------------------
        eye_open_l_raw = abs(lm[159].y - lm[145].y)
        eye_open_r_raw = abs(lm[386].y - lm[374].y)
        face_height_norm = (y_max - y_min) / h
        eye_scale_factor = 15.0
        
        result.eye_openness_left = min(1.0, (eye_open_l_raw / max(0.001, face_height_norm)) * eye_scale_factor)
        result.eye_openness_right = min(1.0, (eye_open_r_raw / max(0.001, face_height_norm)) * eye_scale_factor)

        result.eyes_visible = (
            result.eye_openness_left > self.config.min_eye_openness and
            result.eye_openness_right > self.config.min_eye_openness
        )

        if not result.eyes_visible:
            result.error_message = f"Eyes closed (L:{result.eye_openness_left:.2f}, R:{result.eye_openness_right:.2f})"
            return result

        # --------------------------------------------------
        # CENTERING
        # --------------------------------------------------
        if not is_crop and self.config.enable_centering_penalty:
            cx = x_min + face_w / 2
            cy = y_min + face_h / 2
            diag = np.sqrt(w**2 + h**2)
            dist = np.sqrt((cx - w/2)**2 + (cy - h/2)**2)
            result.centering_penalty = float(dist / diag)

        # --------------------------------------------------
        # SCORE
        # --------------------------------------------------
        yaw_score = 1.0 - abs(result.yaw) / self.config.max_yaw_threshold
        pitch_score = 1.0 - abs(result.pitch) / self.config.max_pitch_threshold
        roll_score = 1.0 - abs(result.roll) / self.config.max_roll_threshold
        
        if self.config.min_face_size_ratio > 0:
            size_score = min(1.0, result.face_size_ratio / self.config.min_face_size_ratio)
        else:
            size_score = 1.0
            
        sharp_score = min(1.0, result.sharpness / 200.0)

        result.quality_score = float(
            0.30 * size_score +
            0.20 * yaw_score +
            0.15 * pitch_score +
            0.15 * roll_score +
            0.20 * sharp_score
        )

        result.is_valid = True
        return result

