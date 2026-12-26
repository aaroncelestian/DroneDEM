#!/usr/bin/env python3
"""
Test the fixed heading-corrected stitching
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from improved_sequential_stitcher import ImprovedSequentialStitcher
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    # Test parameters
    metadata_csv = "image_metadata_with_xmp_corrected.csv"
    image_dir = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/Flight1"
    
    # Create stitcher
    stitcher = ImprovedSequentialStitcher(
        metadata_csv=metadata_csv,
        image_directory=image_dir
    )
    
    # Test with 4 consecutive images
    test_images = [
        "DJI_20250910080948_0021_D.DNG",
        "DJI_20250910080954_0023_D.DNG", 
        "DJI_20250910080957_0024_D.DNG",
        "DJI_20250910081000_0025_D.DNG"
    ]
    
    logger.info(f"Testing fixed heading correction with {len(test_images)} images")
    
    # Run stitching
    result_path = stitcher.stitch_specific_sequence(test_images)
    
    if result_path:
        logger.info(f"✅ Fixed heading-corrected stitching completed: {result_path}")
    else:
        logger.error("❌ Fixed heading-corrected stitching failed")

if __name__ == "__main__":
    main()
