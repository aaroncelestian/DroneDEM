#!/usr/bin/env python3
"""
Test script for the spatial mosaic stitcher
"""

import sys
from pathlib import Path
import pandas as pd
from spatial_mosaic_stitcher import SpatialMosaicStitcher
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_spatial_stitcher():
    """Test the spatial stitcher on the drone dataset"""
    
    # Use the correct paths
    metadata_csv = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/Flight1"
    output_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/robust_stitching_test"
    
    # Test with a subset first
    max_images = 50
    
    logger.info("="*60)
    logger.info("TESTING SPATIAL MOSAIC STITCHER")
    logger.info("="*60)
    
    try:
        # Initialize spatial stitcher
        logger.info(f"Initializing spatial mosaic stitcher...")
        logger.info(f"Metadata CSV: {metadata_csv}")
        logger.info(f"Image directory: {image_directory}")
        logger.info(f"Max images: {max_images}")
        
        stitcher = SpatialMosaicStitcher(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            max_images=max_images
        )
        
        # Load and analyze metadata
        logger.info("Loading metadata and building spatial index...")
        df = stitcher.load_metadata()
        logger.info(f"Loaded {len(df)} images for processing")
        
        # Print dataset statistics
        logger.info("\nDATASET STATISTICS:")
        logger.info("-" * 30)
        logger.info(f"Total images: {len(df)}")
        if 'altitude_msl' in df.columns:
            logger.info(f"Altitude range: {df['altitude_msl'].min():.1f} - {df['altitude_msl'].max():.1f} m MSL")
            logger.info(f"Average altitude: {df['altitude_msl'].mean():.1f} m MSL")
        logger.info(f"Ground sample distance: {stitcher.gsd:.3f} m/pixel")
        logger.info(f"Overlap threshold: {stitcher.overlap_threshold:.2f}")
        
        # Analyze spatial distribution
        if len(df) >= 2:
            lat_diff = df['latitude'].max() - df['latitude'].min()
            lon_diff = df['longitude'].max() - df['longitude'].min()
            logger.info(f"GPS coverage: {lat_diff:.6f}° lat × {lon_diff:.6f}° lon")
            
            # Test spatial overlap detection
            test_overlaps = []
            for i in range(min(5, len(df))):
                overlapping_images = stitcher.find_overlapping_images(i, max_neighbors=10)
                test_overlaps.append(len(overlapping_images))
                logger.info(f"Image {i}: {len(overlapping_images)} overlapping neighbors")
            
            if test_overlaps:
                logger.info(f"Average overlapping neighbors: {sum(test_overlaps)/len(test_overlaps):.1f}")
        
        # Start stitching process
        start_time = time.time()
        logger.info("\nStarting spatial mosaic stitching process...")
        
        # Create output path
        output_path = Path(output_directory) / "spatial_stitched_mosaic.png"
        
        # Generate mosaic
        mosaic_path = stitcher.save_mosaic(str(output_path), (10000, 8000))
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Print results
        logger.info("\nSTITCHING RESULTS:")
        logger.info("-" * 30)
        logger.info(f"Processing time: {processing_time:.1f} seconds")
        logger.info(f"Images processed: {len(df)}")
        logger.info(f"Successful registrations: {len(stitcher.registration_results)}")
        logger.info(f"Success rate: {len(stitcher.registration_results)/len(df)*100:.1f}%")
        logger.info(f"Mosaic saved: {mosaic_path}")
        
        # Analyze registration methods used
        if stitcher.registration_results:
            method_counts = {}
            detector_counts = {}
            confidence_scores = []
            overlap_areas = []
            inlier_counts = []
            
            for result in stitcher.registration_results:
                reg = result['registration']
                method = reg['method']
                method_counts[method] = method_counts.get(method, 0) + 1
                
                if 'detector' in reg:
                    detector = reg['detector']
                    detector_counts[detector] = detector_counts.get(detector, 0) + 1
                
                if 'confidence' in reg:
                    confidence_scores.append(reg['confidence'])
                
                if 'overlap_area' in result:
                    overlap_areas.append(result['overlap_area'])
                
                if 'num_inliers' in reg:
                    inlier_counts.append(reg['num_inliers'])
            
            logger.info("\nREGISTRATION ANALYSIS:")
            logger.info("-" * 30)
            logger.info("Methods used:")
            for method, count in method_counts.items():
                logger.info(f"  {method}: {count} images")
            
            logger.info("Feature detectors used:")
            for detector, count in detector_counts.items():
                logger.info(f"  {detector}: {count} images")
            
            if confidence_scores:
                logger.info(f"Confidence scores: {min(confidence_scores):.3f} - {max(confidence_scores):.3f} (avg: {sum(confidence_scores)/len(confidence_scores):.3f})")
            
            if overlap_areas:
                logger.info(f"Spatial overlap areas: {min(overlap_areas):.3f} - {max(overlap_areas):.3f} (avg: {sum(overlap_areas)/len(overlap_areas):.3f})")
            
            if inlier_counts:
                logger.info(f"Inlier counts: {min(inlier_counts)} - {max(inlier_counts)} (avg: {sum(inlier_counts)/len(inlier_counts):.1f})")
        
        # Generate detailed report
        report_path = stitcher.generate_registration_report(output_directory)
        logger.info(f"Detailed report saved: {report_path}")
        
        # Compare with previous results
        logger.info("\nCOMPARISON WITH PREVIOUS METHODS:")
        logger.info("-" * 30)
        logger.info("GPS-guided stitcher (original): 10/332 images (3.0% success rate)")
        logger.info(f"Robust multi-scale stitcher: 5/50 images (10.0% success rate)")
        logger.info(f"Advanced GPS stitcher: 1/50 images (2.0% success rate)")
        logger.info(f"Spatial mosaic stitcher: {len(stitcher.registration_results)}/{len(df)} images ({len(stitcher.registration_results)/len(df)*100:.1f}% success rate)")
        
        if len(stitcher.registration_results) > 0:
            improvement_vs_original = (len(stitcher.registration_results)/len(df)) / (10/332)
            improvement_vs_robust = (len(stitcher.registration_results)/len(df)) / (5/50)
            logger.info(f"Improvement vs original GPS: {improvement_vs_original:.1f}x better")
            logger.info(f"Improvement vs robust: {improvement_vs_robust:.1f}x better")
        
        logger.info("\nKEY IMPROVEMENTS IN SPATIAL STITCHER:")
        logger.info("- Spatial indexing with KD-tree for efficient neighbor queries")
        logger.info("- Image footprint overlap calculation")
        logger.info("- Non-sequential processing based on actual spatial overlap")
        logger.info("- Multi-detector feature matching (SIFT, ORB, AKAZE)")
        logger.info("- RANSAC geometric verification with inlier optimization")
        logger.info("- Non-linear least squares refinement")
        logger.info("- Breadth-first mosaic construction from overlapping regions")
        
        return True
        
    except Exception as e:
        logger.error(f"Error during spatial stitching test: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_spatial_stitcher()
    if success:
        print("\n✅ Spatial stitcher test completed successfully!")
        print("Check the output directory for the spatial mosaic and detailed report.")
    else:
        print("\n❌ Spatial stitcher test failed!")
        sys.exit(1)
