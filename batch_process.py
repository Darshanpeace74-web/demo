
import os
import subprocess
from pathlib import Path

def main():
    input_root = Path("input_images")
    output_root = Path("output")
    
    # Robust settings verified on dharshan + RELAXED constraints for others
    cmd_template = [
        "python3", "-m", "selector.rollercoaster_selector",
        "--face-size", "0.004",
        "--eye-threshold", "0.0",
        "--min-score", "0.0",
        "--min-sharpness", "0.0",
        "--max-yaw", "90.0",
        "--max-pitch", "90.0"
    ]
    
    # Iterate over all subdirectories
    for item in sorted(input_root.iterdir()):
        if item.is_dir():
            person_name = item.name
            print(f"\n🚀 Processing {person_name}...")
            
            # Input/Output paths
            input_dir = item
            output_dir = output_root / f"{person_name}_final"
            
            # Construct command
            cmd = cmd_template + [
                "--input", str(input_dir),
                "--output", str(output_dir)
            ]
            
            try:
                subprocess.run(cmd, check=True)
                print(f"✅ Completed {person_name}")
            except subprocess.CalledProcessError as e:
                print(f"❌ Failed {person_name}: {e}")

if __name__ == "__main__":
    main()
