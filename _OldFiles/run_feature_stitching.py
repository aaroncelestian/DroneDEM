#!/usr/bin/env python3
"""
Simple script to run pure feature-based stitching with your project
"""

import sys
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Run feature stitching with your actual project paths"""
    
    # Import after path setup
    from pure_feature_stitcher import PureFeatureStitcher
    
    # Your project paths
    base_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM")
    
    # Use your existing files
    metadata_csv = str(base_dir / "image_metadata_with_xmp_corrected.csv")
    feature_matches_json = str(base_dir / "feature_matching/feature_matches.json")
    
    # Try to find your image directory
    possible_image_dirs = [
        "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002",
        "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/images",
        "/Users/aaroncelestian/Desktop/drone_images", 
        "/Users/aaroncelestian/Documents/drone_images",
        "/Users/aaroncelestian/Downloads/drone_images"
    ]
    
    image_directory = None
    for img_dir in possible_image_dirs:
        if Path(img_dir).exists() and any(Path(img_dir).iterdir()):
            image_directory = img_dir
            logger.info(f"Found images in: {img_dir}")
            break
    
    if not image_directory:
        logger.error("No image directory found. Please specify the path to your DNG files.")
        logger.info("Expected locations checked:")
        for img_dir in possible_image_dirs:
            logger.info(f"  - {img_dir}")
        return
    
    # Create the stitcher
    logger.info("Initializing pure feature-based stitcher...")
    stitcher = PureFeatureStitcher(
        metadata_csv=metadata_csv,
        image_directory=image_directory,
        feature_matches_json=feature_matches_json
    )
    
    try:
        # Start with a small test
        logger.info("Creating feature-based mosaic (testing with 30 images)...")
        output_path = stitcher.create_mosaic(
            output_path="feature_stitched_mosaic.png",
            max_images=30,
            target_size=(6000, 4000)
        )
        
        logger.info(f"✅ SUCCESS: Feature-based mosaic saved to {output_path}")
        logger.info("If this looks good, you can increase max_images for full mosaic")
        
    except Exception as e:
        logger.error(f"❌ FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🚀 Starting Pure Feature-Based Image Stitching")
    print("=" * 50)
    main()
