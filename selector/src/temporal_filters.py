"""
Temporal Filters for Roller Coaster Photo Selection

Implements temporal intelligence for:
- Emotion Peak Detection: Boost frames with expression spikes
- Anti-Blink Temporal Guard: Reject frames with blinks in adjacent frames
- Motion Shock Filter: Penalize frames during G-force jolts
"""

from collections import deque
from typing import Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class TemporalFrameState:
    """State for a single frame used in temporal analysis."""
    frame_index: int
    face_score: float
    aesthetic_score: float
    eye_openness: float  # Average of left/right
    face_box: Tuple[int, int, int, int]  # (x, y, w, h)
    is_valid: bool = True


class EmotionPeakDetector:
    """
    Detects sudden expression spikes (screaming, laughing, surprise).
    
    Tracks the rate of change in expression scores:
    - Δ(face_score): Change in face quality/expression
    - Δ(aesthetic_score): Change in NIMA aesthetic energy
    
    Frames with sudden spikes receive a score boost.
    """
    
    def __init__(
        self,
        peak_threshold: float = 0.15,
        peak_multiplier: float = 1.15,
        window_size: int = 3,
    ):
        """
        Args:
            peak_threshold: Minimum Δ score to trigger boost
            peak_multiplier: Score multiplier for detected peaks
            window_size: Frames to consider for derivative calculation
        """
        self.peak_threshold = peak_threshold
        self.peak_multiplier = peak_multiplier
        self.window_size = window_size
        
        # History buffers per person_id
        self._face_history: dict[int, deque] = {}
        self._aesthetic_history: dict[int, deque] = {}
    
    def update(
        self,
        person_id: int,
        face_score: float,
        aesthetic_score: float,
    ) -> float:
        """
        Update history and compute emotion peak boost.
        
        Args:
            person_id: Unique rider identifier
            face_score: Current face quality score
            aesthetic_score: Current NIMA aesthetic score
            
        Returns:
            Boost multiplier (1.0 = no boost, >1.0 = peak detected)
        """
        # Initialize history if needed
        if person_id not in self._face_history:
            self._face_history[person_id] = deque(maxlen=self.window_size)
            self._aesthetic_history[person_id] = deque(maxlen=self.window_size)
        
        face_hist = self._face_history[person_id]
        aesthetic_hist = self._aesthetic_history[person_id]
        
        # Compute derivatives if we have history
        boost = 1.0
        if len(face_hist) >= 2:
            # Compute Δ as difference from average of recent history
            prev_face_avg = sum(face_hist) / len(face_hist)
            prev_aesthetic_avg = sum(aesthetic_hist) / len(aesthetic_hist)
            
            delta_face = face_score - prev_face_avg
            delta_aesthetic = aesthetic_score - prev_aesthetic_avg
            
            # Combined delta (weighted toward expression energy)
            combined_delta = 0.6 * delta_face + 0.4 * delta_aesthetic
            
            # Apply boost if peak detected
            if combined_delta > self.peak_threshold:
                boost = self.peak_multiplier
        
        # Update history
        face_hist.append(face_score)
        aesthetic_hist.append(aesthetic_score)
        
        return boost
    
    def reset(self, person_id: Optional[int] = None):
        """Reset history for one or all persons."""
        if person_id is None:
            self._face_history.clear()
            self._aesthetic_history.clear()
        else:
            self._face_history.pop(person_id, None)
            self._aesthetic_history.pop(person_id, None)


class AntiBlinkGuard:
    """
    Temporal guard to reject frames with blinks in adjacent frames.
    
    Maintains a sliding window of eye states. Frames are rejected if:
    - Eyes are closed in the current frame, OR
    - Eyes were closed in adjacent frames (±N frames)
    
    This ensures zero blink artifacts in the final output.
    """
    
    def __init__(
        self,
        window_size: int = 5,
        min_eye_openness: float = 0.85,
    ):
        """
        Args:
            window_size: Number of frames to check (before + after)
            min_eye_openness: Threshold for "open" eyes
        """
        self.window_size = window_size
        self.min_eye_openness = min_eye_openness
        
        # Eye state history per person: deque of (frame_idx, eye_openness)
        self._eye_history: dict[int, deque] = {}
        
        # Pending frames waiting for future context
        self._pending_frames: dict[int, List[Tuple[int, float]]] = {}
    
    def record_eye_state(
        self,
        person_id: int,
        frame_index: int,
        eye_openness: float,
    ):
        """Record eye state for a frame."""
        if person_id not in self._eye_history:
            self._eye_history[person_id] = deque(maxlen=self.window_size * 2 + 1)
        
        self._eye_history[person_id].append((frame_index, eye_openness))
    
    def is_blink_free(
        self,
        person_id: int,
        frame_index: int,
        current_eye_openness: float,
    ) -> bool:
        """
        Check if frame is free from blinks in the temporal window.
        
        Args:
            person_id: Unique rider identifier
            frame_index: Current frame index
            current_eye_openness: Eye openness of current frame
            
        Returns:
            True if no blinks detected in window, False otherwise
        """
        # First check: current frame must have open eyes
        if current_eye_openness < self.min_eye_openness:
            return False
        
        # Check history for adjacent blinks
        if person_id not in self._eye_history:
            return True  # No history, assume OK
        
        history = self._eye_history[person_id]
        half_window = self.window_size // 2
        
        for hist_frame_idx, hist_eye_openness in history:
            # Check if within window
            if abs(hist_frame_idx - frame_index) <= half_window:
                if hist_eye_openness < self.min_eye_openness:
                    # Found a blink in adjacent frame
                    return False
        
        return True
    
    def reset(self, person_id: Optional[int] = None):
        """Reset history for one or all persons."""
        if person_id is None:
            self._eye_history.clear()
            self._pending_frames.clear()
        else:
            self._eye_history.pop(person_id, None)
            self._pending_frames.pop(person_id, None)


class MotionShockFilter:
    """
    Filters frames during high G-force jolts that cause motion blur.
    
    Monitors face_box displacement between consecutive frames.
    If displacement exceeds threshold, the frame weight is lowered.
    """
    
    def __init__(
        self,
        max_displacement: float = 0.15,
        penalty: float = 0.3,
    ):
        """
        Args:
            max_displacement: Max face center displacement as ratio of image width
            penalty: Score penalty for motion shocks (subtracted from score)
        """
        self.max_displacement = max_displacement
        self.penalty = penalty
        
        # Last known face position per person: (center_x, center_y)
        self._last_position: dict[int, Tuple[float, float]] = {}
        self._last_frame_idx: dict[int, int] = {}
    
    def compute_penalty(
        self,
        person_id: int,
        frame_index: int,
        face_box: Tuple[int, int, int, int],
        image_width: int,
    ) -> float:
        """
        Compute motion shock penalty for a frame.
        
        Args:
            person_id: Unique rider identifier
            frame_index: Current frame index
            face_box: Face bounding box (x, y, w, h)
            image_width: Width of the source image
            
        Returns:
            Penalty to subtract from score (0.0 = no penalty)
        """
        x, y, w, h = face_box
        center_x = x + w / 2
        center_y = y + h / 2
        
        penalty = 0.0
        
        if person_id in self._last_position:
            last_x, last_y = self._last_position[person_id]
            last_frame = self._last_frame_idx[person_id]
            
            # Only check if consecutive or near-consecutive frames
            frame_gap = frame_index - last_frame
            if frame_gap > 0 and frame_gap <= 3:
                # Compute displacement
                displacement = ((center_x - last_x) ** 2 + (center_y - last_y) ** 2) ** 0.5
                normalized_displacement = displacement / image_width
                
                # Apply penalty if exceeds threshold
                if normalized_displacement > self.max_displacement:
                    # Scale penalty based on how much it exceeds
                    excess = (normalized_displacement - self.max_displacement) / self.max_displacement
                    penalty = min(self.penalty, self.penalty * excess)
        
        # Update last position
        self._last_position[person_id] = (center_x, center_y)
        self._last_frame_idx[person_id] = frame_index
        
        return penalty
    
    def get_displacement(
        self,
        person_id: int,
        face_box: Tuple[int, int, int, int],
        image_width: int,
    ) -> float:
        """
        Get raw displacement value for logging/debugging.
        
        Returns:
            Normalized displacement (0-1), or 0 if no history
        """
        if person_id not in self._last_position:
            return 0.0
        
        x, y, w, h = face_box
        center_x = x + w / 2
        center_y = y + h / 2
        
        last_x, last_y = self._last_position[person_id]
        displacement = ((center_x - last_x) ** 2 + (center_y - last_y) ** 2) ** 0.5
        
        return displacement / image_width
    
    def reset(self, person_id: Optional[int] = None):
        """Reset history for one or all persons."""
        if person_id is None:
            self._last_position.clear()
            self._last_frame_idx.clear()
        else:
            self._last_position.pop(person_id, None)
            self._last_frame_idx.pop(person_id, None)


class TemporalFilterStack:
    """
    Combined temporal filter stack for easy integration.
    
    Applies all temporal filters in sequence and returns
    the final adjusted score.
    """
    
    def __init__(
        self,
        enable_emotion_peak: bool = True,
        emotion_peak_threshold: float = 0.15,
        emotion_peak_multiplier: float = 1.15,
        enable_anti_blink: bool = True,
        anti_blink_window: int = 5,
        min_eye_openness: float = 0.85,
        enable_motion_shock: bool = True,
        max_displacement: float = 0.15,
        motion_penalty: float = 0.3,
    ):
        self.enable_emotion_peak = enable_emotion_peak
        self.enable_anti_blink = enable_anti_blink
        self.enable_motion_shock = enable_motion_shock
        
        self.emotion_detector = EmotionPeakDetector(
            peak_threshold=emotion_peak_threshold,
            peak_multiplier=emotion_peak_multiplier,
        ) if enable_emotion_peak else None
        
        self.blink_guard = AntiBlinkGuard(
            window_size=anti_blink_window,
            min_eye_openness=min_eye_openness,
        ) if enable_anti_blink else None
        
        self.motion_filter = MotionShockFilter(
            max_displacement=max_displacement,
            penalty=motion_penalty,
        ) if enable_motion_shock else None
    
    def process_frame(
        self,
        person_id: int,
        frame_index: int,
        base_score: float,
        face_score: float,
        aesthetic_score: float,
        eye_openness: float,
        face_box: Tuple[int, int, int, int],
        image_width: int,
    ) -> Tuple[float, bool, dict]:
        """
        Process a frame through all temporal filters.
        
        Args:
            person_id: Unique rider identifier
            frame_index: Current frame index
            base_score: Initial fused score
            face_score: Face quality score
            aesthetic_score: NIMA aesthetic score
            eye_openness: Average eye openness
            face_box: Face bounding box (x, y, w, h)
            image_width: Width of the source image
            
        Returns:
            Tuple of (adjusted_score, is_valid, debug_info)
        """
        adjusted_score = base_score
        is_valid = True
        debug_info = {}
        
        # 1. Emotion Peak Detection
        if self.emotion_detector:
            boost = self.emotion_detector.update(person_id, face_score, aesthetic_score)
            if boost > 1.0:
                adjusted_score *= boost
                debug_info["emotion_peak_boost"] = boost
        
        # 2. Anti-Blink Guard
        if self.blink_guard:
            self.blink_guard.record_eye_state(person_id, frame_index, eye_openness)
            blink_free = self.blink_guard.is_blink_free(
                person_id, frame_index, eye_openness
            )
            if not blink_free:
                is_valid = False
                debug_info["blink_rejected"] = True
        
        # 3. Motion Shock Filter
        if self.motion_filter:
            motion_penalty = self.motion_filter.compute_penalty(
                person_id, frame_index, face_box, image_width
            )
            if motion_penalty > 0:
                adjusted_score -= motion_penalty
                debug_info["motion_penalty"] = motion_penalty
        
        # Clamp final score
        adjusted_score = max(0.0, min(1.0, adjusted_score))
        
        return adjusted_score, is_valid, debug_info
    
    def reset(self):
        """Reset all filter histories."""
        if self.emotion_detector:
            self.emotion_detector.reset()
        if self.blink_guard:
            self.blink_guard.reset()
        if self.motion_filter:
            self.motion_filter.reset()
