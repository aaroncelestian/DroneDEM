#!/usr/bin/env python3
"""
Test script for GPS-Feature Mosaic Stitcher
"""

import logging
from pathlib import Path
from gps_feature_mosaic_stitcher import GPSFeatureMosaicStitcher

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_gps_feature_mosaic():
    """Test the new GPS-Feature mosaic approach"""
    
    # Paths
    metadata_csv = "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002"
    feature_matches_json = "feature_matching/feature_matches.json"
    
    # Check if files exist
    if not Path(metadata_csv).exists():
        logger.error(f"Metadata file not found: {metadata_csv}")
        return False
    
    if not Path(image_directory).exists():
        logger.error(f"Image directory not found: {image_directory}")
        return False
    
    # Feature matches are optional
    if not Path(feature_matches_json).exists():
        logger.warning(f"Feature matches not found: {feature_matches_json} - will use GPS positioning only")
        feature_matches_json = None
    
    try:
        logger.info("=" * 60)
        logger.info("TESTING GPS-FEATURE MOSAIC STITCHER")
        logger.info("=" * 60)
        
        # Initialize stitcher
        stitcher = GPSFeatureMosaicStitcher(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            feature_matches_json=feature_matches_json,
            max_images=20  # Start with small test
        )
        
        # Test metadata loading
        logger.info("Step 1: Loading and filtering metadata...")
        df = stitcher.load_metadata()
        logger.info(f"✓ Loaded {len(df)} nadir images")
        
        # Test feature match loading
        logger.info("Step 2: Loading feature matches...")
        feature_matches = stitcher.load_feature_matches()
        if feature_matches:
            logger.info(f"✓ Loaded {len(feature_matches)} feature match pairs")
        else:
            logger.info("✓ No feature matches - using GPS positioning only")
        
        # Test initial positioning
        logger.info("Step 3: Calculating GPS-based positions...")
        positions = stitcher.calculate_initial_positions()
        logger.info(f"✓ Calculated positions for {len(positions)} images")
        
        # Test overlap detection
        logger.info("Step 4: Testing overlap detection...")
        overlaps_found = 0
        for i in range(min(5, len(positions))):  # Test first 5 images
            overlapping = stitcher.find_overlapping_images(i, overlap_threshold=0.3)
            if overlapping:
                overlaps_found += len(overlapping)
                logger.info(f"  Image {i} overlaps with {len(overlapping)} other images")
        logger.info(f"✓ Found {overlaps_found} overlap relationships")
        
        # Create test mosaic
        logger.info("Step 5: Creating north-oriented mosaic...")
        output_path = "test_gps_feature_mosaic.tiff"
        result_path = stitcher.save_mosaic(output_path, (4000, 3000))  # Smaller for testing
        
        logger.info("=" * 60)
        logger.info("GPS-FEATURE MOSAIC TEST COMPLETED SUCCESSFULLY!")
        logger.info(f"✓ Mosaic saved to: {result_path}")
        logger.info("=" * 60)
        
        return True
        
    except Exception as e:
        logger.error(f"GPS-Feature mosaic test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_gps_feature_mosaic()
    if success:
        print("\n🎉 GPS-Feature mosaic test PASSED!")
    else:
        print("\n❌ GPS-Feature mosaic test FAILED!")
