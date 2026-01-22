"""
Score fusion logic for final photo quality.

Combines:
- Face quality score
- Aesthetic (NIMA) score
- Technical quality score

Designed for CCTV / real-world images.
"""

from typing import Optional


def fuse_scores(
    face_score: float,
    aesthetic_score: Optional[float] = None,
    technical_score: Optional[float] = None,
) -> float:
    """
    Weighted fusion of multiple quality scores.

    All scores are expected in range [0, 1].
    """

    # ---------------- SAFE DEFAULTS ----------------
    face_score = float(face_score or 0.0)
    aesthetic_score = float(aesthetic_score or 0.0)
    technical_score = float(technical_score or 0.0)

    # ---------------- WEIGHTS (CCTV-TUNED) ----------------
    # Face quality matters most
    W_FACE = 0.50
    W_AESTHETIC = 0.30
    W_TECHNICAL = 0.20

    final_score = (
        W_FACE * face_score +
        W_AESTHETIC * aesthetic_score +
        W_TECHNICAL * technical_score
    )

    # Clamp safety
    final_score = max(0.0, min(1.0, final_score))

    return float(final_score)


def fuse_scores_rollercoaster(
    face_score: float,
    technical_score: float,
    aesthetic_score: float,
    centering_penalty: float = 0.0,
    expression_intensity: Optional[float] = None,
    confidence_score: Optional[float] = None,
    emotion_peak_boost: float = 1.0,
) -> float:
    """
    Roller coaster-optimized score fusion.
    
    Prioritizes biometric clarity and "emotional energy":
    - W_FACE = 0.65: Biometric clarity and pose
    - W_TECHNICAL = 0.25: Local face sharpness
    - W_AESTHETIC = 0.10: Emotion energy proxy
    
    Final score is confidence-weighted: Final = Fused × Confidence
    
    Args:
        face_score: Quality score from FaceAnalyzer [0, 1]
        technical_score: Face sharpness score [0, 1]
        aesthetic_score: NIMA aesthetic score [0, 1]
        centering_penalty: Normalized distance from center [0, 1]
        expression_intensity: Optional explicit expression score [0, 1]
        confidence_score: Optional face detection confidence [0, 1]
        emotion_peak_boost: Multiplier for emotion peaks (1.0 = no boost)
        
    Returns:
        Final fused score in [0, 1]
    """
    
    # ---------------- SAFE DEFAULTS ----------------
    face_score = float(face_score or 0.0)
    technical_score = float(technical_score or 0.0)
    aesthetic_score = float(aesthetic_score or 0.0)
    centering_penalty = float(centering_penalty or 0.0)
    
    # ---------------- WEIGHTS (ROLLER COASTER OPTIMIZED) ----------------
    W_FACE = 0.70       # Biometric clarity and pose
    W_TECHNICAL = 0.20  # Local face sharpness
    W_AESTHETIC = 0.10  # Emotion energy proxy
    
    # If expression intensity is provided, boost the face score
    if expression_intensity is not None:
        face_score = 0.7 * face_score + 0.3 * float(expression_intensity)
    
    # Base weighted fusion
    fused_score = (
        W_FACE * face_score +
        W_TECHNICAL * technical_score +
        W_AESTHETIC * aesthetic_score
    )
    
    # Apply centering penalty (subtract, don't multiply)
    # Max penalty is controlled by weight in config (default 0.1)
    fused_score -= 0.1 * centering_penalty
    
    # 🔥 Apply emotion peak boost
    fused_score *= emotion_peak_boost
    
    # 🔥 Apply confidence weighting: Final = Fused × Confidence
    if confidence_score is not None:
        confidence_score = float(confidence_score)
        fused_score *= confidence_score
    
    # Clamp safety
    final_score = max(0.0, min(1.0, fused_score))
    
    return float(final_score)
