
import os
import shutil
import re
from pathlib import Path

def process_directory(base_dir, max_keep=5):
    base_dir = Path(base_dir)
    print(f"\n🏆 Processing {base_dir.name}...")
    
    # 1. Flatten: Move all files from subfolders to base_dir
    #    naming collision handling?
    files_with_scores = []
    
    # Iterate person folders
    for person_dir in base_dir.glob("person_*"):
        if not person_dir.is_dir(): continue
        
        for f in person_dir.glob("*"):
            if not f.is_file(): continue
            # Move to base immediately to linearize
            # Use unique temp name
            temp_name = f"{person_dir.name}_{f.name}" # person_01_score_0.55_...
            dest = base_dir / temp_name
            shutil.move(str(f), str(dest))
            
        # Remove empty dir
        try: person_dir.rmdir()
        except: pass
            
    # 2. Collect ALL images in base_dir
    all_files = []
    for f in base_dir.glob("*"):
        if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            all_files.append(f)
            
    # 3. Parse scores
    # name format: person_01_score_0.534_rank_01_....jpeg
    scored_files = []
    for f in all_files:
        match = re.search(r"score_(\d+\.\d+)_", f.name)
        score = 0.0
        if match:
            score = float(match.group(1))
        
        scored_files.append({
            "path": f,
            "score": score,
            "name": f.name
        })
        
    # 4. Sort DESCENDING by score
    scored_files.sort(key=lambda x: x["score"], reverse=True)
    
    # 5. Keep Top N
    keep = scored_files[:max_keep]
    discard = scored_files[max_keep:]
    
    print(f"   📊 Found {len(scored_files)} total images")
    print(f"   ✅ Keeping Top {len(keep)} (Score range: {keep[-1]['score']:.3f} - {keep[0]['score']:.3f})" if keep else "   ⚠️ No images found")
    
    # Delete discards
    for item in discard:
        try:
            item["path"].unlink()
            # print(f"      🗑️ Deleted {item['path'].name} (Score: {item['score']:.3f})")
        except: pass
        
    # 6. Rename Keepers: Name_01.jpeg, Name_02.jpeg
    person_name = base_dir.name.replace("_final", "")
    print(f"   📝 Renaming finals for {person_name}...")
    
    for idx, item in enumerate(keep):
        f = item["path"]
        new_name = f"{person_name}_{idx+1:02d}{f.suffix}"
        dest = base_dir / new_name
        if f != dest:
            f.rename(dest)
            print(f"      Mapped {f.name} -> {new_name} (Score: {item['score']:.3f})")
            
    # Cleanup any "rejected" folder (if recreated)
    rej = base_dir / "rejected"
    if rej.exists(): shutil.rmtree(rej)

def main():
    output_root = Path("output")
    for final_dir in output_root.glob("*_final"):
        if final_dir.is_dir():
            process_directory(final_dir)

if __name__ == "__main__":
    main()
