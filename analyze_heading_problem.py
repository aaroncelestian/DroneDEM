#!/usr/bin/env python3
"""
Analyze the heading problem by examining individual rotated images
"""

import cv2
import numpy as np
import pandas as pd
import rawpy
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_and_rotate_image(image_path, rotation_angle):
    """Load DNG and apply rotation"""
    with rawpy.imread(str(image_path)) as raw:
        rgb_image = raw.postprocess(
            use_camera_wb=True,
            half_size=True,  # Smaller for analysis
            no_auto_bright=True,
            output_bps=8,
            bright=1.0
        )
    
    h, w = rgb_image.shape[:2]
    center = (w // 2, h // 2)
    
    rotation_matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
    
    # Calculate new dimensions
    cos_angle = abs(rotation_matrix[0, 0])
    sin_angle = abs(rotation_matrix[0, 1])
    
    new_w = int((h * sin_angle) + (w * cos_angle))
    new_h = int((h * cos_angle) + (w * sin_angle))
    
    # Adjust rotation matrix for new center
    rotation_matrix[0, 2] += (new_w / 2) - center[0]
    rotation_matrix[1, 2] += (new_h / 2) - center[1]
    
    rotated = cv2.warpAffine(
        rgb_image, 
        rotation_matrix, 
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )
    
    return rotated

def main():
    # Load metadata
    metadata_csv = "image_metadata_with_xmp_corrected.csv"
    df = pd.read_csv(metadata_csv)
    
    # Test images
    test_images = [
        "DJI_20250910080948_0021_D.DNG",  # 340.3°
        "DJI_20250910080954_0023_D.DNG",  # 318.1°
        "DJI_20250910080957_0024_D.DNG",  # 303.9°
        "DJI_20250910081000_0025_D.DNG",  # 310.5°
    ]
    
    image_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/Flight1")
    
    logger.info("Analyzing heading problem...")
    logger.info("The goal is to make all images point the same direction (north)")
    
    for filename in test_images:
        # Get metadata
        row = df[df['filename'] == filename]
        if row.empty:
            continue
            
        flight_heading = row.iloc[0]['flight_heading']
        image_path = image_dir / filename
        
        if not image_path.exists():
            continue
        
        logger.info(f"\n=== {filename} ===")
        logger.info(f"Flight heading: {flight_heading:.1f}°")
        
        # Test different rotation strategies
        strategies = [
            ("no_rotation", 0),
            ("current_method", -flight_heading + 360 if flight_heading > 180 else -flight_heading),
            ("simple_negative", -flight_heading),
            ("to_zero", -flight_heading),
            ("normalize_to_north", 360 - flight_heading if flight_heading != 0 else 0),
        ]
        
        for strategy_name, angle in strategies:
            try:
                rotated = load_and_rotate_image(image_path, angle)
                output_path = f"analysis_{filename[:-4]}_{strategy_name}_{angle:.1f}deg.jpg"
                cv2.imwrite(output_path, cv2.cvtColor(rotated, cv2.COLOR_RGB2BGR))
                logger.info(f"  {strategy_name}: {angle:.1f}° -> {output_path}")
            except Exception as e:
                logger.error(f"  {strategy_name}: Failed - {e}")
    
    logger.info("\nNow examine the output images:")
    logger.info("1. Look for which rotation makes images appear in the same orientation")
    logger.info("2. The shoreline and road should align similarly across all images")
    logger.info("3. Find the strategy that makes all images 'point north' consistently")

if __name__ == "__main__":
    main()
