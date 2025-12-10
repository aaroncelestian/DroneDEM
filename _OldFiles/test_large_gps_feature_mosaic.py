#!/usr/bin/env python3
"""
Test script for GPS-Feature Mosaic Stitcher with larger dataset
"""

import logging
import time
from pathlib import Path
from gps_feature_mosaic_stitcher import GPSFeatureMosaicStitcher

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_large_gps_feature_mosaic():
    """Test the GPS-Feature mosaic approach with larger dataset"""
    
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
        logger.info("=" * 70)
        logger.info("TESTING GPS-FEATURE MOSAIC STITCHER - LARGE DATASET")
        logger.info("=" * 70)
        
        start_time = time.time()
        
        # Test with progressively larger datasets
        test_sizes = [50, 100]  # Start with 50, then 100 images
        
        for max_images in test_sizes:
            logger.info(f"\n{'='*50}")
            logger.info(f"TESTING WITH {max_images} IMAGES")
            logger.info(f"{'='*50}")
            
            # Initialize stitcher
            stitcher = GPSFeatureMosaicStitcher(
                metadata_csv=metadata_csv,
                image_directory=image_directory,
                feature_matches_json=feature_matches_json,
                max_images=max_images
            )
            
            # Test metadata loading
            logger.info(f"Step 1: Loading metadata for {max_images} images...")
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
            
            # Test overlap detection (sample)
            logger.info("Step 4: Testing overlap detection...")
            overlaps_found = 0
            sample_size = min(10, len(positions))
            for i in range(sample_size):
                overlapping = stitcher.find_overlapping_images(i, overlap_threshold=0.3)
                if overlapping:
                    overlaps_found += len(overlapping)
            logger.info(f"✓ Found {overlaps_found} overlap relationships (sampled {sample_size} images)")
            
            # Create mosaic with appropriate size
            logger.info("Step 5: Creating large north-oriented mosaic...")
            if max_images <= 50:
                mosaic_size = (8000, 6000)
            else:
                mosaic_size = (12000, 9000)  # Larger for more images
            
            output_path = f"large_gps_feature_mosaic_{max_images}images.tiff"
            
            mosaic_start_time = time.time()
            result_path = stitcher.save_mosaic(output_path, mosaic_size)
            mosaic_time = time.time() - mosaic_start_time
            
            logger.info(f"✓ Mosaic created in {mosaic_time:.1f} seconds")
            logger.info(f"✓ Mosaic saved to: {result_path}")
            
            # Report file size
            if Path(result_path).exists():
                file_size_mb = Path(result_path).stat().st_size / (1024 * 1024)
                logger.info(f"✓ File size: {file_size_mb:.1f} MB")
        
        total_time = time.time() - start_time
        
        logger.info("\n" + "=" * 70)
        logger.info("LARGE DATASET GPS-FEATURE MOSAIC TEST COMPLETED SUCCESSFULLY!")
        logger.info(f"✓ Total processing time: {total_time:.1f} seconds")
        logger.info("=" * 70)
        
        return True
        
    except Exception as e:
        logger.error(f"Large dataset GPS-Feature mosaic test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_large_gps_feature_mosaic()
    if success:
        print("\n🎉 Large dataset GPS-Feature mosaic test PASSED!")
    else:
        print("\n❌ Large dataset GPS-Feature mosaic test FAILED!")
