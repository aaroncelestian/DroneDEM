#!/usr/bin/env python3
"""
Debug heading rotation to understand the correct rotation logic
"""

import cv2
import numpy as np
import pandas as pd
import rawpy
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_dng_image(image_path):
    """Load DNG image"""
    with rawpy.imread(str(image_path)) as raw:
        rgb_image = raw.postprocess(
            use_camera_wb=True,
            half_size=False,
            no_auto_bright=True,
            output_bps=8,
            bright=1.0
        )
    return rgb_image

def rotate_image(image, angle, filename):
    """Rotate image and save debug output"""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    
    # Create rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Calculate new dimensions to avoid cropping
    cos_angle = abs(rotation_matrix[0, 0])
    sin_angle = abs(rotation_matrix[0, 1])
    
    new_w = int((h * sin_angle) + (w * cos_angle))
    new_h = int((h * cos_angle) + (w * sin_angle))
    
    # Adjust rotation matrix for new center
    rotation_matrix[0, 2] += (new_w / 2) - center[0]
    rotation_matrix[1, 2] += (new_h / 2) - center[1]
    
    # Apply rotation
    rotated = cv2.warpAffine(
        image, 
        rotation_matrix, 
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )
    
    # Save debug image
    output_path = f"debug_rotation_{filename}_{angle:.1f}deg.jpg"
    cv2.imwrite(output_path, cv2.cvtColor(rotated, cv2.COLOR_RGB2BGR))
    logger.info(f"Saved rotated image: {output_path}")
    
    return rotated

def main():
    # Load metadata
    metadata_csv = "image_metadata_with_xmp_corrected.csv"
    df = pd.read_csv(metadata_csv)
    
    # Test with first image
    test_row = df.iloc[0]  # DJI_20250910080948_0021_D.DNG
    filename = test_row['filename']
    flight_heading = test_row['flight_heading']
    
    logger.info(f"Testing with {filename}")
    logger.info(f"Flight heading: {flight_heading:.1f}°")
    
    # Load image
    image_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/Flight1")
    image_path = image_dir / filename
    
    if not image_path.exists():
        logger.error(f"Image not found: {image_path}")
        return
    
    image = load_dng_image(image_path)
    logger.info(f"Loaded image: {image.shape}")
    
    # Save original
    cv2.imwrite("debug_original.jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    
    # Test different rotation strategies
    logger.info("\nTesting rotation strategies:")
    
    # Current implementation: -heading
    rotate_image(image, -flight_heading, "current_negative_heading")
    logger.info(f"1. Current (-heading): {-flight_heading:.1f}°")
    
    # Alternative: heading to north (360 - heading)
    north_correction = 360 - flight_heading if flight_heading > 180 else -flight_heading
    rotate_image(image, north_correction, "north_correction")
    logger.info(f"2. North correction: {north_correction:.1f}°")
    
    # Alternative: direct heading
    rotate_image(image, flight_heading, "direct_heading")
    logger.info(f"3. Direct heading: {flight_heading:.1f}°")
    
    # Alternative: 90 - heading (if camera is rotated)
    camera_correction = 90 - flight_heading
    rotate_image(image, camera_correction, "camera_correction")
    logger.info(f"4. Camera correction (90-heading): {camera_correction:.1f}°")
    
    logger.info("\nCheck the debug images to see which rotation makes the image point north")
    logger.info("The correct rotation should align the image so that north is up")

if __name__ == "__main__":
    main()
