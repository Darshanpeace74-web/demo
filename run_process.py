
import sys
import logging
from run_moderate_mode import main as run_selection
from flatten_moderate_results import main as run_flattening

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

def run_pipeline():
    print("="*60)
    print("🎢 STARTING ROLLER COASTER PHOTO SELECTION PIPELINE")
    print("="*60)
    print("Configuration: Moderate Mode")
    print("  • Eye Threshold: 0.50 (Strict)")
    print("  • Sharpness:     20.0 (Tolerant)")
    print("  • Output:        Clean folders in 'output/'")
    print("="*60)

    try:
        # Step 1: Run Selection
        print("\n▶ STEP 1: Analyzing and Selecting Images...")
        run_selection()
        
        # Step 2: Run Flattening/Cleanup
        print("\n▶ STEP 2: Organizing and Cleaning Output...")
        run_flattening()
        
        print("\n" + "="*60)
        print("✅ PIPELINE COMPLETE")
        print("   Check the 'output/' directory for your images.")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ PIPELINE FAILED: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_pipeline()
