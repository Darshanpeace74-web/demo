
import os
import shutil
from pathlib import Path

def prune_directory(base_dir, max_files=5):
    base_dir = Path(base_dir)
    print(f"\n✂️ Pruning {base_dir.name}...")
    
    # 1. Remove 'rejected' folder
    rejected_dir = base_dir / "rejected"
    if rejected_dir.exists():
        shutil.rmtree(rejected_dir)
        print("   -> Deleted 'rejected' folder")
        
    # 2. Collect all images
    all_images = []
    for f in base_dir.glob("*.jp*g"): # jpg, jpeg
        if not f.is_file(): continue
        all_images.append(f)
    
    # Sort by current filename (p01_top_01...) to prioritize P1 then rank
    all_images.sort(key=lambda x: x.name)
    
    # 3. Enforce Total Limit
    if len(all_images) > max_files:
        print(f"   ⚠️ Found {len(all_images)} images, keeping best {max_files}...")
        for f in all_images[max_files:]:
            f.unlink()
            print(f"      🗑️ Deleted {f.name}")
        all_images = all_images[:max_files]
    
    # 4. Rename to simple rank: Name_01.jpg, Name_02.jpg...
    person_name = base_dir.name.replace("_final", "")
    print(f"   📝 Renaming {len(all_images)} images for {person_name}...")
    
    for idx, f in enumerate(all_images):
        new_name = f"{person_name}_{idx+1:02d}{f.suffix}"
        dest = base_dir / new_name
        if f != dest:
            f.rename(dest)
            print(f"      Mapped {f.name} -> {new_name}")

def main():
    output_root = Path("output")
    for final_dir in output_root.glob("*_final"):
        if final_dir.is_dir():
            prune_directory(final_dir, max_files=5)

if __name__ == "__main__":
    main()
