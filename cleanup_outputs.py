
import shutil
from pathlib import Path

def cleanup_outputs():
    output_root = Path("output")
    if not output_root.exists():
        print("Output directory not found.")
        return

    print("\n🧹 Starting Cleanup...")

    # 1. Remove *_final and *_elite directories
    for p in output_root.glob("*"):
        if not p.is_dir(): continue
        
        if p.name.endswith("_final") or p.name.endswith("_elite"):
            print(f"   🗑️ Deleting {p.name}...")
            shutil.rmtree(p)

    # 2. Clean up *_moderate directories (Remove subfolders)
    for p in output_root.glob("*_moderate"):
        if not p.is_dir(): continue
        
        print(f"   ✨ Polishing {p.name}...")
        
        # Check for subdirectories and remove them
        for item in p.glob("*"):
            if item.is_dir():
                print(f"      ❌ Removing subfolder: {item.name}")
                shutil.rmtree(item)
            elif item.name == ".DS_Store":
                item.unlink()

    print("\n✅ Cleanup Complete. Only flat *_moderate folders remain.")

if __name__ == "__main__":
    cleanup_outputs()
