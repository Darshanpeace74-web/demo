
import os
import sys
import shutil
from pathlib import Path
import logging

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from selector.rollercoaster_selector import RollerCoasterSelector
from selector.src.rollercoaster_config import get_moderate_config

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

def main():
    input_root = Path("input_images")
    output_root = Path("output")
    
    # Use the Moderate configuration
    config = get_moderate_config()
    
    # Iterate over all subdirectories
    for item in sorted(input_root.iterdir()):
        if item.is_dir():
            person_name = item.name
            logger.info(f"\n🚀 Running MODERATE MODE for {person_name}...")
            
            input_dir = item
            
            # Use distinct output directory
            # This will create output/dharshan_moderate/best_images/person_XX
            moderate_output_base = output_root / f"{person_name}_moderate"
            best_images_dir = moderate_output_base / "best_images"
            rejected_dir = moderate_output_base / "rejected"
            
            # Clean previous run
            if moderate_output_base.exists():
                shutil.rmtree(moderate_output_base)
            
            # Initialize Selector with Moderate Config
            selector = RollerCoasterSelector(config)
            
            # Run Processing
            stats = selector.process_directory(input_dir, best_images_dir)
            
            # Post-processing: Move 'rejected' out of 'best_images' to be a sibling
            nested_rejected = best_images_dir / "rejected"
            if nested_rejected.exists():
                if rejected_dir.exists():
                    shutil.rmtree(rejected_dir)
                shutil.move(str(nested_rejected), str(rejected_dir))
                logger.info(f"   📂 Moved rejected archive to {rejected_dir}")
                
            # Flatten "best_images" to "best_images/Person_XX.jpg" if needed?
            # User previously wanted flattened "p01_top_01...".
            # Currently 'process_directory' creates 'best_images/person_01/score_....jpg'.
            # Leaving as is for now, but user output pref might be flattened. 
            # I'll stick to the Elite structure (best_images/person_01) to keep it organized unless specified otherwise for this run.
            
            logger.info(f"✅ Completed {person_name}: {stats['valid']} valid frames found.")

if __name__ == "__main__":
    main()
