
import cv2
import sys
from pathlib import Path
import numpy as np

# Adjust path to find selector module
sys.path.append(".")
from selector.src.face_analyzer import FaceAnalyzer

def scan_dir(person_name):
    input_dir = Path("input_images") / person_name
    if not input_dir.exists():
        print(f"❌ Directory not found: {input_dir}")
        return

    print(f"\n--- Analyzing {person_name} ({len(list(input_dir.glob('*')))} files) ---")
    
    # Use Robust Mode
    analyzer = FaceAnalyzer({
        "min_detection_confidence": 0.4,
        "min_face_size_ratio": 0.0,
        "min_eye_openness": 0.0,
        "min_sharpness": 0.0, # accept all to measure
        "strict_focus_mode": False,
        "enable_robust_fallback": True 
    })
    
    max_sharpness = 0.0
    valid_faces = 0
    
    for f in sorted(input_dir.glob("*")):
        if f.suffix.lower() not in ['.jpg', '.jpeg', '.png']: continue
        
        img = cv2.imread(str(f))
        if img is None: continue
        
        res = analyzer.analyze_face_quality(img)
        
        if res.face_detected:
            valid_faces += 1
            max_sharpness = max(max_sharpness, res.sharpness)
            print(f"  {f.name}: Sharpness={res.sharpness:.1f}, Size={res.face_size_ratio*100:.2f}%")
        else:
            print(f"  {f.name}: No face ({res.error_message})")
            
    print(f"  => Max Sharpness in {person_name}: {max_sharpness:.1f}")

if __name__ == "__main__":
    targets = ["Sri", "kanish", "harshad", "Surersh"]
    for t in targets:
        scan_dir(t)
