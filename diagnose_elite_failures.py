
import cv2
import sys
import os
from pathlib import Path
import logging

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from selector.src.face_analyzer import FaceAnalyzer
from selector.src.rollercoaster_config import get_elite_config

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def diagnose_directory(input_dir_path):
    input_dir = Path(input_dir_path)
    if not input_dir.exists():
        print(f"Directory not found: {input_dir}")
        return

    # Load ELITE config
    config = get_elite_config()
    
    # Create FaceAnalyzer config matching RollerCoasterSelector.__init__
    analyzer_config = {
        "min_detection_confidence": 0.4,
        "max_num_faces": 5,
        "min_eye_openness": config.min_eye_openness,
        "min_face_size_ratio": config.min_face_size_ratio,
        
        # Pose normalization (degrees / 100 approx matches face_w ratio)
        "max_yaw_threshold": config.max_yaw_threshold / 100.0,
        "max_pitch_threshold": config.max_pitch_threshold / 100.0,
        "max_roll_threshold": config.max_roll_threshold / 100.0,
        
        "min_sharpness": config.min_face_sharpness,
        "strict_focus_mode": config.strict_focus_mode,
        "enable_robust_fallback": True
    }
    
    analyzer = FaceAnalyzer(analyzer_config)
    
    print(f"\n🔍 Diagnosing {input_dir.name} against ELITE thresholds:")
    print(f"   - Min Sharpness: {config.min_face_sharpness}")
    print(f"   - Min Size: {config.min_face_size_ratio}")
    print(f"   - Min Eye: {config.min_eye_openness}")
    print("-" * 60)
    print(f"{'FILE':<20} | {'SHARP':<8} | {'SIZE':<8} | {'EYE(L/R)':<12} | {'RESULT'}")
    print("-" * 60)

    for file_path in sorted(input_dir.glob("*.[jJ][pP]*[gG]")): # jpg, jpeg
        img = cv2.imread(str(file_path))
        if img is None: continue
        
        result = analyzer.analyze_face_quality(img)
        
        fname = file_path.name[:20]
        
        sharp_val = result.sharpness
        size_val = result.face_size_ratio
        eye_l = result.eye_openness_left
        eye_r = result.eye_openness_right
        
        # Check against Elite Thresholds manually to show WHY it failed
        fail_reasons = []
        if sharp_val < config.min_face_sharpness: fail_reasons.append(f"Blur({sharp_val:.1f})")
        if size_val < config.min_face_size_ratio: fail_reasons.append(f"Small({size_val:.3f})")
        if eye_l < config.min_eye_openness or eye_r < config.min_eye_openness: fail_reasons.append(f"Eyes({min(eye_l, eye_r):.2f})")
        
        status = "✅ PASS" if not fail_reasons else f"❌ {', '.join(fail_reasons)}"
        
        print(f"{fname:<20} | {sharp_val:<8.1f} | {size_val:<8.3f} | {eye_l:.2f}/{eye_r:.2f}    | {status}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        target = sys.argv[1]
    else:
        target = "input_images/dharshan"
        
    diagnose_directory(target)
