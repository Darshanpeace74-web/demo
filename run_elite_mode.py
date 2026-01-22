
import os
import sys
import shutil
from pathlib import Path
import logging

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from selector.rollercoaster_selector import RollerCoasterSelector
from selector.src.rollercoaster_config import get_elite_config

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

def main():
    input_root = Path("input_images")
    output_root = Path("output")
    
    # Use the strict Elite configuration
    config = get_elite_config()
    
    # Iterate over all subdirectories
    for item in sorted(input_root.iterdir()):
        if item.is_dir():
            person_name = item.name
            logger.info(f"\n🚀 Running ELITE MODE for {person_name}...")
            
            input_dir = item
            # Use distinct output directory to disable flattening behavior from previous scripts
            # This will create output/dharshan_elite/best_images/person_XX
            # Note: The Selector class itself structures output as output_dir/person_ID.
            # So if we want output/dharshan_elite/best_images/person_XX, 
            # we should pass output/dharshan_elite/best_images as the output dir.
            
            elite_output_base = output_root / f"{person_name}_elite"
            best_images_dir = elite_output_base / "best_images"
            rejected_dir = elite_output_base / "rejected"
            
            # Clean previous run
            if elite_output_base.exists():
                shutil.rmtree(elite_output_base)
            
            # Initialize Selector with Elite Config
            selector = RollerCoasterSelector(config)
            
            # Run Processing
            # Selector saves to:
            # - best_images_dir/person_XX
            # - best_images_dir/rejected/person_XX
            stats = selector.process_directory(input_dir, best_images_dir)
            
            # Post-processing: Move 'rejected' out of 'best_images' to be a sibling
            # Goal: 
            #   output/X_elite/best_images/
            #   output/X_elite/rejected/
            
            nested_rejected = best_images_dir / "rejected"
            if nested_rejected.exists():
                if rejected_dir.exists():
                    shutil.rmtree(rejected_dir)
                shutil.move(str(nested_rejected), str(rejected_dir))
                logger.info(f"   📂 Moved rejected archive to {rejected_dir}")
            
            logger.info(f"✅ Completed {person_name}: {stats['valid']} valid frames found.")

if __name__ == "__main__":
    main()
