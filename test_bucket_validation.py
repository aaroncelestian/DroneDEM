#!/usr/bin/env python3
"""
Test script to validate GSD using Home Depot buckets in image 0057_D.DNG
"""

import pandas as pd
from pathlib import Path
import logging
from bucket_scale_validator import BucketScaleValidator
import utm

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def find_image_0057():
    """Find the image file DJI_20250910081136_0057_D.DNG"""
    
    # Common image directories to check
    search_paths = [
        Path.cwd() / "assets",
        Path.cwd() / "images", 
        Path.cwd() / "raw_images",
        Path.cwd(),
        Path.home() / "Desktop",
        Path.home() / "Downloads"
    ]
    
    target_filename = "DJI_20250910081136_0057_D.DNG"
    
    for search_path in search_paths:
        if search_path.exists():
            # Check direct path
            image_path = search_path / target_filename
            if image_path.exists():
                return image_path
            
            # Check subdirectories
            for subdir in search_path.iterdir():
                if subdir.is_dir():
                    image_path = subdir / target_filename
                    if image_path.exists():
                        return image_path
    
    return None

def get_image_metadata():
    """Get metadata for image 0057_D.DNG"""
    
    metadata_path = Path.cwd() / "image_metadata_with_xmp_corrected_gps_coordinates.csv"
    
    if not metadata_path.exists():
        logger.error(f"Metadata file not found: {metadata_path}")
        return None
    
    try:
        df = pd.read_csv(metadata_path)
        
        # Find the specific image
        image_row = df[df['filename'] == 'DJI_20250910081136_0057_D.DNG']
        
        if image_row.empty:
            logger.error("Image DJI_20250910081136_0057_D.DNG not found in metadata")
            return None
        
        metadata = image_row.iloc[0]
        
        # Convert GPS to UTM
        utm_x, utm_y, zone_num, zone_letter = utm.from_latlon(metadata['latitude'], metadata['longitude'])
        
        return {
            'filename': metadata['filename'],
            'latitude': metadata['latitude'],
            'longitude': metadata['longitude'],
            'altitude_msl': metadata['altitude'],
            'utm_x': utm_x,
            'utm_y': utm_y,
            'utm_zone': f"{zone_num}{zone_letter}"
        }
        
    except Exception as e:
        logger.error(f"Error reading metadata: {e}")
        return None

def calculate_theoretical_gsd(altitude_agl: float) -> float:
    """Calculate theoretical GSD using DJI Mini 4 Pro specs"""
    
    # DJI Mini 4 Pro camera parameters (corrected values)
    focal_length_mm = 6.72
    sensor_width_mm = 9.6
    image_width_px = 4000
    
    gsd = (altitude_agl * sensor_width_mm) / (focal_length_mm * image_width_px)
    return gsd

def main():
    """Main validation test"""
    
    print("=== Home Depot Bucket Scale Validation Test ===")
    print("Target image: DJI_20250910081136_0057_D.DNG")
    print("Reference objects: Home Depot 5-gallon buckets")
    print("Bucket specs: 14.5\" height, 11.872\" diameter")
    print()
    
    # Get image metadata
    print("1. Loading image metadata...")
    metadata = get_image_metadata()
    
    if not metadata:
        print("ERROR: Could not load image metadata")
        return
    
    print(f"   Image: {metadata['filename']}")
    print(f"   GPS: {metadata['latitude']:.6f}, {metadata['longitude']:.6f}")
    print(f"   Altitude MSL: {metadata['altitude_msl']:.1f}m")
    print(f"   UTM: {metadata['utm_x']:.1f}, {metadata['utm_y']:.1f} (Zone {metadata['utm_zone']})")
    
    # Estimate ground level and AGL altitude
    ground_level_estimate = 1197.2  # From previous analysis
    altitude_agl = metadata['altitude_msl'] - ground_level_estimate
    print(f"   Estimated AGL altitude: {altitude_agl:.1f}m")
    
    # Calculate theoretical GSD
    print("\n2. Calculating theoretical GSD...")
    theoretical_gsd = calculate_theoretical_gsd(altitude_agl)
    print(f"   Theoretical GSD: {theoretical_gsd:.4f} m/px")
    
    # Expected bucket size in pixels
    expected_bucket_diameter_px = 0.3015 / theoretical_gsd  # 11.872 inches in meters / GSD
    print(f"   Expected bucket diameter: {expected_bucket_diameter_px:.1f} pixels")
    
    # Find image file
    print("\n3. Locating image file...")
    image_path = find_image_0057()
    
    if not image_path:
        print("   ERROR: Image file DJI_20250910081136_0057_D.DNG not found")
        print("   Please ensure the image file is available in one of these locations:")
        print("   - ./assets/")
        print("   - ./images/")
        print("   - ./raw_images/")
        print("   - Current directory")
        print("   - Desktop")
        print("   - Downloads")
        return
    
    print(f"   Found image: {image_path}")
    
    # Initialize bucket validator
    print("\n4. Initializing bucket scale validator...")
    validator = BucketScaleValidator()
    
    # Detect buckets in the image
    print("\n5. Detecting Home Depot buckets...")
    detected_buckets = validator.detect_buckets_in_image(str(image_path), debug_output=True)
    
    if not detected_buckets:
        print("   No buckets detected. This could be due to:")
        print("   - Buckets not visible or too small in the image")
        print("   - Color detection parameters need adjustment")
        print("   - Image quality or lighting issues")
        return
    
    print(f"   Detected {len(detected_buckets)} potential buckets")
    
    # Calculate GSD from buckets
    print("\n6. Calculating GSD from bucket measurements...")
    bucket_gsd = validator.calculate_gsd_from_buckets(detected_buckets)
    
    if bucket_gsd is None:
        print("   ERROR: Could not calculate GSD from detected buckets")
        return
    
    print(f"   Bucket-derived GSD: {bucket_gsd:.4f} m/px")
    
    # Validate and compare
    print("\n7. Validation Results:")
    validation = validator.validate_existing_gsd(str(image_path), theoretical_gsd, altitude_agl)
    
    if validation['validation_successful']:
        print(f"   ✓ Validation successful!")
        print(f"   Theoretical GSD: {validation['calculated_gsd']:.4f} m/px")
        print(f"   Bucket GSD: {validation['bucket_gsd']:.4f} m/px")
        print(f"   Error: {validation['gsd_error_percent']:.1f}%")
        print(f"   Correction factor: {validation['gsd_ratio']:.3f}")
        
        if validation['gsd_error_percent'] > 10:
            print(f"   ⚠️  Significant error detected!")
            print(f"   Recommended corrected altitude: {validation['corrected_altitude_m']:.1f}m AGL")
        else:
            print(f"   ✓ GSD calculation appears accurate")
        
        # Bucket details
        print(f"\n   Detected bucket details:")
        for i, bucket in enumerate(validation['buckets']):
            gsd_from_bucket = 0.3015 / bucket['diameter_px']
            print(f"     Bucket {i+1}: center=({bucket['center_x']}, {bucket['center_y']}), "
                  f"diameter={bucket['diameter_px']:.1f}px, GSD={gsd_from_bucket:.4f} m/px")
    
    else:
        print(f"   ✗ Validation failed: {validation.get('error', 'Unknown error')}")
    
    print(f"\n8. Summary:")
    print(f"   The bucket validation provides ground truth measurements to verify")
    print(f"   the accuracy of GPS-based positioning and GSD calculations.")
    print(f"   Any significant discrepancies indicate systematic errors that")
    print(f"   should be corrected for accurate mosaic alignment.")

if __name__ == "__main__":
    main()
