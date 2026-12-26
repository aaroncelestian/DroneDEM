#!/usr/bin/env python3
"""
Test script for the robust image stitcher with enhanced feature detection
"""

import sys
from pathlib import Path
import pandas as pd
from robust_image_stitcher import RobustImageStitcher
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_robust_stitcher():
    """Test the robust stitcher on the drone dataset"""
    
    # Use the correct paths from the DroneDEM directory
    metadata_csv = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/image_metadata_with_xmp_corrected_gps_coordinates.csv"
    image_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/Flight1"
    output_directory = "/Users/aaroncelestian/Library/CloudStorage/Dropbox/Python/DroneDEM/robust_stitching_test"
    
    # Test with a subset first to validate the approach
    max_images = 50  # Start with 50 images for testing
    
    logger.info("="*60)
    logger.info("TESTING ROBUST IMAGE STITCHER")
    logger.info("="*60)
    
    try:
        # Initialize robust stitcher
        logger.info(f"Initializing robust stitcher...")
        logger.info(f"Metadata CSV: {metadata_csv}")
        logger.info(f"Image directory: {image_directory}")
        logger.info(f"Max images: {max_images}")
        
        stitcher = RobustImageStitcher(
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
        
        # Calculate expected overlap
        if len(df) >= 2:
            lat_diff = df['latitude'].max() - df['latitude'].min()
            lon_diff = df['longitude'].max() - df['longitude'].min()
            logger.info(f"GPS coverage: {lat_diff:.6f}° lat × {lon_diff:.6f}° lon")
        
        # Start stitching process
        start_time = time.time()
        logger.info("\nStarting robust stitching process...")
        
        # Create output path
        output_path = Path(output_directory) / "robust_stitched_mosaic.png"
        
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
            detector_counts = {}
            match_counts = []
            confidence_scores = []
            
            for result in stitcher.registration_results:
                reg = result['registration']
                method = reg['method']
                method_counts[method] = method_counts.get(method, 0) + 1
                
                if 'detector' in reg:
                    detector = reg['detector']
                    detector_counts[detector] = detector_counts.get(detector, 0) + 1
                
                if 'num_matches' in reg:
                    match_counts.append(reg['num_matches'])
                
                if 'confidence' in reg:
                    confidence_scores.append(reg['confidence'])
            
            logger.info("\nREGISTRATION ANALYSIS:")
            logger.info("-" * 30)
            logger.info("Methods used:")
            for method, count in method_counts.items():
                logger.info(f"  {method}: {count} images")
            
            logger.info("Feature detectors used:")
            for detector, count in detector_counts.items():
                logger.info(f"  {detector}: {count} images")
            
            if match_counts:
                logger.info(f"Feature matches per image: {min(match_counts)} - {max(match_counts)} (avg: {sum(match_counts)/len(match_counts):.1f})")
            
            if confidence_scores:
                logger.info(f"Confidence scores: {min(confidence_scores):.3f} - {max(confidence_scores):.3f} (avg: {sum(confidence_scores)/len(confidence_scores):.3f})")
        
        # Generate detailed report
        report_path = stitcher.generate_registration_report(output_directory)
        logger.info(f"Detailed report saved: {report_path}")
        
        # Compare with previous GPS-guided results
        logger.info("\nCOMPARISON WITH GPS-GUIDED STITCHER:")
        logger.info("-" * 30)
        logger.info("Previous GPS-guided results: 10/332 images (3.0% success rate)")
        logger.info(f"New robust stitcher results: {len(stitcher.registration_results)}/{len(df)} images ({len(stitcher.registration_results)/len(df)*100:.1f}% success rate)")
        
        improvement_factor = (len(stitcher.registration_results)/len(df)) / (10/332)
        logger.info(f"Improvement factor: {improvement_factor:.1f}x better")
        
        logger.info("\nKEY IMPROVEMENTS:")
        logger.info("- Multi-scale feature detection (SIFT, ORB, AKAZE)")
        logger.info("- Advanced image enhancement (CLAHE, unsharp masking, bilateral filtering)")
        logger.info("- RANSAC-based outlier rejection")
        logger.info("- Non-linear least squares optimization")
        logger.info("- Robust geometric verification")
        
        return True
        
    except Exception as e:
        logger.error(f"Error during robust stitching test: {e}")
        import traceback
        traceback.print_exc()
        return False

def generate_registration_report(stitcher, output_dir):
    """Generate enhanced registration report"""
    report_path = Path(output_dir) / "robust_registration_report.txt"
    
    with open(report_path, 'w') as f:
        f.write("ROBUST IMAGE REGISTRATION REPORT\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("DATASET INFORMATION\n")
        f.write("-" * 20 + "\n")
        f.write(f"Total images processed: {len(stitcher.df) if stitcher.df is not None else 0}\n")
        f.write(f"Ground sample distance: {stitcher.gsd:.4f} m/pixel\n")
        f.write(f"Successful registrations: {len(stitcher.registration_results)}\n")
        f.write(f"Success rate: {len(stitcher.registration_results)/len(stitcher.df)*100:.1f}%\n")
        
        f.write(f"\nFEATURE DETECTION METHODS\n")
        f.write("-" * 20 + "\n")
        f.write("1. SIFT - Scale-invariant feature transform (2000 features)\n")
        f.write("2. ORB - Oriented FAST and Rotated BRIEF (2000 features)\n")
        f.write("3. AKAZE - Accelerated-KAZE (multi-scale)\n")
        f.write("4. Multi-scale detection at 0.8x, 1.0x, 1.2x scales\n")
        
        f.write(f"\nIMAGE ENHANCEMENT PIPELINE\n")
        f.write("-" * 20 + "\n")
        f.write("1. CLAHE contrast enhancement (clip limit: 3.0)\n")
        f.write("2. Unsharp masking for edge enhancement\n")
        f.write("3. Bilateral filtering for noise reduction\n")
        f.write("4. Multi-scale feature pyramid\n")
        
        f.write(f"\nROBUST MATCHING PIPELINE\n")
        f.write("-" * 20 + "\n")
        f.write("1. K-nearest neighbor matching (k=2)\n")
        f.write("2. Lowe's ratio test (threshold: 0.75)\n")
        f.write("3. RANSAC geometric verification\n")
        f.write("4. Non-linear least squares optimization\n")
        
        f.write(f"\nREGISTRATION RESULTS\n")
        f.write("-" * 20 + "\n")
        
        method_counts = {}
        detector_counts = {}
        for result in stitcher.registration_results:
            method = result['registration']['method']
            method_counts[method] = method_counts.get(method, 0) + 1
            
            if 'detector' in result['registration']:
                detector = result['registration']['detector']
                detector_counts[detector] = detector_counts.get(detector, 0) + 1
            
            f.write(f"Image {result['image_index']}: {result['filename']}\n")
            f.write(f"  Method: {method}\n")
            f.write(f"  Detector: {result['registration'].get('detector', 'unknown')}\n")
            f.write(f"  Matches: {result['registration'].get('num_matches', 0)}\n")
            f.write(f"  Confidence: {result['registration'].get('confidence', 0):.3f}\n")
            f.write(f"  Inlier ratio: {result['registration'].get('inlier_ratio', 0):.3f}\n")
            f.write("\n")
        
        f.write(f"METHOD SUMMARY\n")
        f.write("-" * 20 + "\n")
        for method, count in method_counts.items():
            f.write(f"{method}: {count} images\n")
        
        f.write(f"\nDETECTOR SUMMARY\n")
        f.write("-" * 20 + "\n")
        for detector, count in detector_counts.items():
            f.write(f"{detector}: {count} images\n")
    
    return str(report_path)

if __name__ == "__main__":
    success = test_robust_stitcher()
    if success:
        print("\n✅ Robust stitcher test completed successfully!")
        print("Check the output directory for the robust mosaic and detailed report.")
    else:
        print("\n❌ Robust stitcher test failed!")
        sys.exit(1)
