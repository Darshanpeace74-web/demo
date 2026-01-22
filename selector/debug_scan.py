
import cv2
import logging
from pathlib import Path
from selector.src.face_analyzer import FaceAnalyzer
from selector.src.rollercoaster_config import get_rollercoaster_config

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def scan_images(input_dir: Path):
    # Get strict config
    config = get_rollercoaster_config()
    
    # Initialize analyzer with looser detection to finding FACES at all, 
    # but then we check against strict metrics
    face_config = {
        "min_detection_confidence": 0.3, # Very loose detection
        "max_num_faces": 5,
        "min_eye_openness": config.min_eye_openness,
        "min_face_size_ratio": config.min_face_size_ratio,
        "max_yaw_threshold": config.max_yaw_threshold / 100,
        "max_pitch_threshold": config.max_pitch_threshold / 100,
        "strict_focus_mode": config.strict_focus_mode,
        "enable_centering_penalty": True
    }
    
    analyzer = FaceAnalyzer(face_config)
    
    print(f"\n🔍 ANALYZING IMAGES IN: {input_dir}")
    print(f"   Strict Thresholds: Eye={config.min_eye_openness}, Size={config.min_face_size_ratio}, Yaw={config.max_yaw_threshold}°")
    print("="*80)
    
    files = sorted([f for f in input_dir.glob("*") if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
    
    for img_path in files:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"❌ {img_path.name}: Unreadable")
            continue
            
        h, w = img.shape[:2]
        result = analyzer.analyze_face_quality(img)
        
        status = "✅ PASS" if result.is_valid else "❌ REJECT"
        print(f"\n📄 {img_path.name} ({w}x{h})")
        
        if not result.face_detected:
            print(f"   ❌ NO FACE DETECTED (Confidence < 0.3)")
            continue
            
        # Print metrics
        print(f"   {status}: {result.error_message}")
        print(f"   • Face Size:  {result.face_size_ratio:.3f} (Threshold: {config.min_face_size_ratio}) {'❌' if result.face_size_ratio < config.min_face_size_ratio else '✅'}")
        print(f"   • Eye Openness: L={result.eye_openness_left:.2f}, R={result.eye_openness_right:.2f} (Threshold: {config.min_eye_openness}) {'❌' if not result.eyes_visible else '✅'}")
        print(f"   • Yaw: {result.yaw*100:.1f}° (Threshold: {config.max_yaw_threshold}°) {'❌' if abs(result.yaw*100) > config.max_yaw_threshold else '✅'}")
        print(f"   • Pitch: {result.pitch*100:.1f}° (Threshold: {config.max_pitch_threshold}°) {'❌' if abs(result.pitch*100) > config.max_pitch_threshold else '✅'}")
        print(f"   • Sharpness: {result.sharpness:.1f}")

if __name__ == "__main__":
    scan_images(Path("input_images/dharshan"))
