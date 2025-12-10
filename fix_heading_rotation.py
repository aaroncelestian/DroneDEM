#!/usr/bin/env python3
"""
Fix heading rotation by testing different rotation formulas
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

def rotate_image_simple(image, angle):
    """Simple rotation without dimension changes for testing"""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, rotation_matrix, (w, h))
    
    return rotated

def main():
    # Load metadata
    metadata_csv = "image_metadata_with_xmp_corrected.csv"
    df = pd.read_csv(metadata_csv)
    
    # Test with first few images to see pattern
    for i in range(3):
        test_row = df.iloc[i]
        filename = test_row['filename']
        flight_heading = test_row['flight_heading']
        
        logger.info(f"\n=== Testing {filename} ===")
        logger.info(f"Flight heading: {flight_heading:.1f}°")
        
        # Load image
        image_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/Flight1")
        image_path = image_dir / filename
        
        if not image_path.exists():
            logger.error(f"Image not found: {image_path}")
            continue
        
        # Load small version for testing
        with rawpy.imread(str(image_path)) as raw:
            rgb_image = raw.postprocess(
                use_camera_wb=True,
                half_size=True,  # Smaller for faster testing
                no_auto_bright=True,
                output_bps=8,
                bright=1.0
            )
        
        # Test key rotation angles
        test_angles = [
            0,  # No rotation
            -flight_heading,  # Current implementation
            360 - flight_heading,  # To north
            flight_heading - 360 if flight_heading > 180 else flight_heading,  # Normalize
            -(flight_heading - 360) if flight_heading > 180 else -flight_heading,  # Reverse normalize
        ]
        
        for j, angle in enumerate(test_angles):
            rotated = rotate_image_simple(rgb_image, angle)
            output_path = f"test_{i}_{filename[:-4]}_angle_{j}_{angle:.1f}deg.jpg"
            cv2.imwrite(output_path, cv2.cvtColor(rotated, cv2.COLOR_RGB2BGR))
            logger.info(f"  {j}: {angle:.1f}° -> {output_path}")

if __name__ == "__main__":
    main()
