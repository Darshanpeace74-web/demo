
import os
import shutil
import re
from pathlib import Path

def flatten_and_rank(base_dir, max_keep=5):
    base_dir = Path(base_dir)
    print(f"\n🏆 Flattening {base_dir.name}...")
    
    best_images_root = base_dir / "best_images"
    if not best_images_root.exists():
        print("   ⚠️ No best_images folder found")
        return

    # 1. Collect all valid images from person subfolders
    # Structure: best_images/person_01/score_0.572_...
    all_scored_images = []
    
    for person_dir in best_images_root.glob("person_*"):
        if not person_dir.is_dir(): continue
        
        for f in person_dir.glob("score_*"):
            if not f.is_file(): continue
            
            # Extract score
            match = re.search(r"score_(\d+\.\d+)_", f.name)
            score = float(match.group(1)) if match else 0.0
            
            all_scored_images.append({
                "path": f,
                "score": score,
                "original_name": f.name
            })
            
    # 2. Sort by Score (Global Ranking for folder)
    # The user wants "Top 5 best images" per directory input
    all_scored_images.sort(key=lambda x: x["score"], reverse=True)
    
    # 3. Keep Top 5
    keep = all_scored_images[:max_keep]
    discard = all_scored_images[max_keep:]
    
    # 4. Move and Rename Keepers to Clean Dir
    # Goal: output/dharshan/dharshan_01.jpg
    person_name = base_dir.name.replace("_moderate", "")
    final_output_dir = base_dir.parent / person_name
    
    if final_output_dir.exists():
        shutil.rmtree(final_output_dir)
    final_output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"   📊 Found {len(all_scored_images)} total candidates. Keeping Top {len(keep)}.")
    
    for idx, item in enumerate(keep):
        src = item["path"]
        ext = src.suffix
        new_name = f"{person_name}_{idx+1:02d}{ext}"
        dst = final_output_dir / new_name
        
        shutil.copy2(src, dst)
        print(f"      ✅ Saved {dst.name} (Score: {item['score']:.3f})")
        
    # 5. Cleanup original _moderate folder to remove "unwanted things"
    print(f"   🧹 Removing cluttered folder: {base_dir}")
    shutil.rmtree(base_dir)

def main():
    output_root = Path("output")
    for mod_dir in output_root.glob("*_moderate"):
        if mod_dir.is_dir():
            flatten_and_rank(mod_dir)

if __name__ == "__main__":
    main()
