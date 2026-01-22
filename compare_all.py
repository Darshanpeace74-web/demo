
import cv2
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))

from selector.src.face_analyzer import FaceAnalyzer
from selector.src.image_utils import apply_letterbox
from selector.src.rollercoaster_config import get_moderate_config

def compare_all():
    config = get_moderate_config()
    face_config = {
        "min_detection_confidence": 0.4,
        "max_num_faces": 5,
        "min_eye_openness": config.min_eye_openness,
        "min_face_size_ratio": config.min_face_size_ratio,
        "max_yaw_threshold": config.max_yaw_threshold / 100,
        "max_pitch_threshold": config.max_pitch_threshold / 100,
        "max_roll_threshold": config.max_roll_threshold / 100,
        "min_sharpness": config.min_face_sharpness,
    }
    analyzer = FaceAnalyzer(face_config)
    
    input_dir = Path("input_images")
    
    print("\n" + "="*80)
    print("📊 SCORE COMPARISON TABLE (Before vs After Padding)")
    print("="*80)
    print(f"{'Folder':<8} {'Img':<5} {'BEFORE':>10} {'AFTER':>10} {'DIFF':>10}")
    print("-"*80)
    
    all_diffs = []
    
    positive_count = 0
    total_count = 0
    
    for folder in sorted(input_dir.iterdir()):
        if not folder.is_dir():
            continue
        
        folder_name = folder.name
        img_num = 1
        
        for img_path in sorted(folder.glob("*.jpeg"))[:5]:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            r_before = analyzer.analyze_face_quality(img)
            img_padded = apply_letterbox(img, 840, 480)
            r_after = analyzer.analyze_face_quality(img_padded)
            
            if r_before.face_detected and r_after.face_detected:
                diff = r_after.quality_score - r_before.quality_score
                all_diffs.append(diff)
                total_count += 1
                if diff > 0.005: 
                    positive_count += 1
                    
                diff_str = f"{diff:>+10.3f}"
                if diff > 0.005:
                    diff_str += " ⚠️" 
                
                print(f"{folder_name:<8} {img_num:<5} {r_before.quality_score:>10.3f} {r_after.quality_score:>10.3f} {diff_str}")
                img_num += 1
    
    print("="*80)
    if all_diffs:
        avg_diff = np.mean(all_diffs)
        print(f"\n📈 OVERALL:")
        print(f"   Avg Diff: {avg_diff:+.3f}")
        print(f"   Images Increased: {positive_count}/{total_count}")

if __name__ == "__main__":
    compare_all()
