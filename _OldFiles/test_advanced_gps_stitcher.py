#!/usr/bin/env python3
"""
Test script for the advanced GPS-guided stitcher
"""

import sys
from pathlib import Path
import pandas as pd
from advanced_gps_stitcher import AdvancedGPSStitcher
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_advanced_gps_stitcher():
    """Test the advanced GPS stitcher on the drone dataset"""
    
    # Use the correct paths
    metadata_csv = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/Flight1"
    output_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/robust_stitching_test"
    
    # Test with a subset first
    max_images = 50
    
    logger.info("="*60)
    logger.info("TESTING ADVANCED GPS-GUIDED STITCHER")
    logger.info("="*60)
    
    try:
        # Initialize advanced GPS stitcher
        logger.info(f"Initializing advanced GPS stitcher...")
        logger.info(f"Metadata CSV: {metadata_csv}")
        logger.info(f"Image directory: {image_directory}")
        logger.info(f"Max images: {max_images}")
        
        stitcher = AdvancedGPSStitcher(
            metadata_csv=metadata_csv,
            image_directory=image_directory,
            max_images=max_images
        )
        
        # Load and analyze metadata
        logger.info("Loading metadata...")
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
        
        # Calculate expected overlap statistics
        if len(df) >= 2:
            lat_diff = df['latitude'].max() - df['latitude'].min()
            lon_diff = df['longitude'].max() - df['longitude'].min()
            logger.info(f"GPS coverage: {lat_diff:.6f}° lat × {lon_diff:.6f}° lon")
            
            # Calculate sequential overlaps
            overlaps = []
            for i in range(1, min(len(df), 10)):  # Check first 10 pairs
                overlap_info = stitcher.calculate_gps_overlap(i-1, i, (1125, 1500))  # Approximate image shape
                overlaps.append(overlap_info['overlap_area'])
            
            if overlaps:
                logger.info(f"Sequential overlap range: {min(overlaps):.3f} - {max(overlaps):.3f} (avg: {sum(overlaps)/len(overlaps):.3f})")
        
        # Start stitching process
        start_time = time.time()
        logger.info("\nStarting advanced GPS-guided stitching process...")
        
        # Create output path
        output_path = Path(output_directory) / "advanced_gps_stitched_mosaic.png"
        
        # Generate mosaic
        mosaic_path = stitcher.save_mosaic(str(output_path), (8000, 6000))
        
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
            confidence_scores = []
            overlap_areas = []
            
            for result in stitcher.registration_results:
                reg = result['registration']
                method = reg['method']
                method_counts[method] = method_counts.get(method, 0) + 1
                
                if 'confidence' in reg:
                    confidence_scores.append(reg['confidence'])
                
                if 'overlap_info' in reg:
                    overlap_areas.append(reg['overlap_info']['overlap_area'])
            
            logger.info("\nREGISTRATION ANALYSIS:")
            logger.info("-" * 30)
            logger.info("Methods used:")
            for method, count in method_counts.items():
                logger.info(f"  {method}: {count} images")
            
            if confidence_scores:
                logger.info(f"Confidence scores: {min(confidence_scores):.3f} - {max(confidence_scores):.3f} (avg: {sum(confidence_scores)/len(confidence_scores):.3f})")
            
            if overlap_areas:
                logger.info(f"GPS overlap areas: {min(overlap_areas):.3f} - {max(overlap_areas):.3f} (avg: {sum(overlap_areas)/len(overlap_areas):.3f})")
        
        # Generate detailed report
        report_path = stitcher.generate_registration_report(output_directory)
        logger.info(f"Detailed report saved: {report_path}")
        
        # Compare with previous results
        logger.info("\nCOMPARISON WITH PREVIOUS METHODS:")
        logger.info("-" * 30)
        logger.info("GPS-guided stitcher (original): 10/332 images (3.0% success rate)")
        logger.info(f"Robust multi-scale stitcher: 5/50 images (10.0% success rate)")
        logger.info(f"Advanced GPS stitcher: {len(stitcher.registration_results)}/{len(df)} images ({len(stitcher.registration_results)/len(df)*100:.1f}% success rate)")
        
        if len(stitcher.registration_results) > 0:
            improvement_vs_original = (len(stitcher.registration_results)/len(df)) / (10/332)
            improvement_vs_robust = (len(stitcher.registration_results)/len(df)) / (5/50)
            logger.info(f"Improvement vs original GPS: {improvement_vs_original:.1f}x better")
            logger.info(f"Improvement vs robust: {improvement_vs_robust:.1f}x better")
        
        logger.info("\nKEY IMPROVEMENTS IN ADVANCED GPS STITCHER:")
        logger.info("- GPS-based overlap calculation and region extraction")
        logger.info("- Intelligent overlap threshold filtering")
        logger.info("- Multi-scale template matching with multiple methods")
        logger.info("- Phase correlation for sub-pixel accuracy")
        logger.info("- Enhanced image preprocessing for aerial imagery")
        logger.info("- Overlap-aware region extraction")
        
        return True
        
    except Exception as e:
        logger.error(f"Error during advanced GPS stitching test: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_advanced_gps_stitcher()
    if success:
        print("\n✅ Advanced GPS stitcher test completed successfully!")
        print("Check the output directory for the advanced mosaic and detailed report.")
    else:
        print("\n❌ Advanced GPS stitcher test failed!")
        sys.exit(1)
