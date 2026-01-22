
import os
import shutil
from pathlib import Path

def flatten_directory(base_dir):
    base_dir = Path(base_dir)
    if not base_dir.exists(): return
    
    print(f"\n📂 Flattening {base_dir.name}...")
    
    # Iterate over person_XX folders
    for person_dir in base_dir.glob("person_*"):
        if not person_dir.is_dir(): continue
        
        # Extract ID (e.g. person_04 -> p04)
        person_id = person_dir.name.replace("person_", "p")
        
        # Move files
        for img_file in person_dir.glob("*"):
            if not img_file.is_file(): continue
            
            # New name: p04_top_01_filename.jpg
            # Note: files are already named "top_XX_filename.jpg"
            new_name = f"{person_id}_{img_file.name}"
            dest_path = base_dir / new_name
            
            shutil.move(str(img_file), str(dest_path))
            print(f"   -> Moved: {new_name}")
            
        # Clean up empty dir
        try:
            person_dir.rmdir()
        except OSError:
            print(f"   ⚠️ Could not remove {person_dir.name} (not empty?)")

def main():
    output_root = Path("output")
    for final_dir in output_root.glob("*_final"):
        if final_dir.is_dir():
            flatten_directory(final_dir)

if __name__ == "__main__":
    main()
