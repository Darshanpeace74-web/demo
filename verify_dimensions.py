
import cv2
from pathlib import Path

def check_dimensions():
    output_dir = Path("output")
    print("\n🔍 CHECKING IMAGE DIMENSIONS (Goal: 840x480 FWVGA+)")
    print("="*60)
    
    images = sorted(list(output_dir.rglob("*.jpeg"))) + sorted(list(output_dir.rglob("*.jpg")))
    
    if not images:
        print("❌ No images found in output directory")
        return
        
    all_correct = True
    count = 0
    for img_path in images:
        if "rejected" in str(img_path):
            continue
            
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        h, w = img.shape[:2]
        status = "✅" if w == 840 and h == 480 else "❌"
        
        if w != 840 or h != 480:
            all_correct = False
            
        print(f"{status} {img_path.parent.name}/{img_path.name}: {w}x{h}")
        count += 1
        
    print("="*60)
    if all_correct and count > 0:
        print(f"✅ SUCCESS: All {count} final images are 840x480")
    else:
        print(f"❌ FAILURE: Some images have incorrect dimensions")

if __name__ == "__main__":
    check_dimensions()
