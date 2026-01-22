
import os
from pathlib import Path

def count_files(directory):
    if not directory.exists(): return 0
    return len([f for f in directory.rglob("*") if f.is_file() and f.name != ".DS_Store"])

def main():
    output_root = Path("output")
    print(f"{'PERSON':<15} | {'VALID':<10} | {'REJECTED':<10} | {'STATUS'}")
    print("-" * 50)
    
    for elite_dir in sorted(output_root.glob("*_elite")):
        person_name = elite_dir.name.replace("_elite", "")
        best_dir = elite_dir / "best_images"
        rejected_dir = elite_dir / "rejected"
        
        valid_count = count_files(best_dir)
        rejected_count = count_files(rejected_dir)
        
        status = "✅ PASSED" if valid_count > 0 else "❌ FAILED"
        print(f"{person_name:<15} | {valid_count:<10} | {rejected_count:<10} | {status}")

if __name__ == "__main__":
    main()
