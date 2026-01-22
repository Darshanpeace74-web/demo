"""
Roller Coaster Photo Selection - Configuration

High-precision biometric-focused settings for filtering 600+ frames
into the 10 most impactful moments per rider.
"""

from dataclasses import dataclass


@dataclass
class RollerCoasterConfig:
    """
    System Source of Truth for roller coaster photo selection.
    
    All thresholds are biometric-strict by design.
    """
    
    # ============================================================
    # BIOMETRIC HARD CONSTRAINTS
    # ============================================================
    
    # Eye State - Hard rejection on closed eyes (STRICT: 0.90)
    min_eye_openness: float = 0.90
    
    # Face Size - Focus on foreground riders only (RELAXED: 5%)
    min_face_size_ratio: float = 0.05
    
    # Pose - Ensure front-facing (STRICT: 15° max)
    max_yaw_threshold: float = 15.0       # degrees
    max_pitch_threshold: float = 15.0     # degrees
    max_roll_threshold: float = 15.0      # degrees
    
    # Focus - Reject blurry faces
    strict_focus_mode: bool = True
    min_face_sharpness: float = 100.0     # Laplacian variance threshold
    
    # ============================================================
    # FACE CENTERING
    # ============================================================
    
    centering_penalty_weight: float = 0.1
    
    # ============================================================
    # IDENTITY TRACKING
    # ============================================================
    
    # IoU threshold for same-person linking
    iou_track_threshold: float = 0.30
    
    # Seat bucket width as ratio of image width
    # e.g., 0.20 = image divided into 5 seat zones
    seat_bucket_width_ratio: float = 0.20
    
    # Seat-Aware Identity Lock: Reject reassignment unless IoU AND seat agree
    seat_locked_tracking: bool = True
    
    # ============================================================
    # TEMPORAL SMOOTHING
    # ============================================================
    
    ema_alpha: float = 0.3                # EMA smoothing factor
    
    # ============================================================
    # ADVANCED TEMPORAL FEATURES
    # ============================================================
    
    # 🔥 Emotion Peak Detection - Boost expression spikes
    enable_emotion_peak_boost: bool = True
    emotion_peak_threshold: float = 0.15  # Min Δ score to trigger boost
    emotion_peak_multiplier: float = 1.15 # Score boost for peaks
    
    # 🔥 Anti-Blink Temporal Guard - Sliding window eye check
    anti_blink_window: int = 5            # Frames to check for blinks
    
    # 🔥 Motion Shock Filter - G-force jolt detection
    enable_motion_shock_filter: bool = True
    max_face_displacement: float = 0.15   # Max displacement as ratio of image width
    motion_shock_penalty: float = 0.3     # Score penalty for motion shocks
    
    # 🔥 Duplicate Frame Suppression - Visual diversity enforcement
    enforce_visual_diversity: bool = True
    min_visual_difference: float = 0.15   # Min pHash hamming distance (0-1 normalized)
    
    # ============================================================
    # OUTPUT POLICY
    # ============================================================
    
    output_limit_per_person: int = 10     # Exactly 10 images per rider
    min_final_score: float = 0.75         # Reject frames below this score
    separate_rejections: bool = True      # Archive rejected frames
    
    # ============================================================
    # SCORE FUSION WEIGHTS (UPDATED)
    # ============================================================
    
    # Confidence-weighted fusion: Final = Fused × Confidence
    weight_face: float = 0.70             # Biometric clarity and pose
    weight_technical: float = 0.20        # Local face sharpness
    weight_aesthetic: float = 0.10        # Emotion energy proxy


# ============================================================
# PRESET CONFIGS
# ============================================================

def get_rollercoaster_config() -> RollerCoasterConfig:
    """Returns the default roller coaster configuration."""
    return get_moderate_config()


def get_strict_config() -> RollerCoasterConfig:
    """Even stricter settings for high-speed rides."""
    return RollerCoasterConfig(
        min_eye_openness=0.90,
        min_face_size_ratio=0.18,
        max_yaw_threshold=15.0,
        min_face_sharpness=120.0,
    )

def get_elite_config() -> RollerCoasterConfig:
    """
    Elite Biometric "Gatekeeper" Config.
    Reflects the strict user requirements:
    - Eye > 0.90 (Zero-Blink)
    - Face Size > 0.15
    - Pose < 15 degrees
    - Strict Focus (100.0)
    - Motion Shock Filter Enabled
    """
    return RollerCoasterConfig(
        # Biometric Gates
        min_eye_openness=0.90,
        min_face_size_ratio=0.15,
        max_yaw_threshold=15.0,
        max_pitch_threshold=15.0,
        max_roll_threshold=15.0,
        min_face_sharpness=100.0,
        strict_focus_mode=True,
        
        # Advanced Logic
        enable_motion_shock_filter=True,
        enable_emotion_peak_boost=True,
        enforce_visual_diversity=True,
        
        # Output Policy
        output_limit_per_person=10,
        min_final_score=0.75,
        separate_rejections=True
    )

def get_moderate_config() -> RollerCoasterConfig:
    """
    Ultra-Relaxed Mode (840x480 FWVGA+):
    - Eye > 0.0 (Accept all)
    - Sharpness > 0.0 (Accept all)
    - Size > 0.1% (Accept tiny faces)
    - Output: Top 5 per person by score
    """
    return RollerCoasterConfig(
        # Ultra-Relaxed Biometric Gates (accept all faces)
        min_eye_openness=0.0, 
        min_face_size_ratio=0.001,
        max_yaw_threshold=90.0,
        max_pitch_threshold=90.0,
        min_face_sharpness=0.0,
        strict_focus_mode=False, 
        
        # Advanced Logic
        enable_motion_shock_filter=False,
        enable_emotion_peak_boost=True,
        enforce_visual_diversity=False,
        
        # Output Policy
        output_limit_per_person=5, 
        min_final_score=0.0,      
        separate_rejections=True
    )
