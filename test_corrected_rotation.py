#!/usr/bin/env python3
"""
Test the corrected rotation logic
"""

import cv2
import numpy as np
import pandas as pd
import rawpy
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def normalize_rotation_angle(heading_deg):
    """Normalize rotation angle like in the corrected implementation"""
    rotation_angle = -heading_deg
    
    # Normalize to [-180, 180] range
    while rotation_angle > 180:
        rotation_angle -= 360
    while rotation_angle < -180:
        rotation_angle += 360
    
    return rotation_angle

def rotate_image(image, angle):
    """Rotate image with proper dimensions"""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    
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
    
    return rotated

def main():
    # Load metadata
    metadata_csv = "image_metadata_with_xmp_corrected.csv"
    df = pd.read_csv(metadata_csv)
    
    # Test with first few images
    test_images = [
        "DJI_20250910080948_0021_D.DNG",  # 340.3°
        "DJI_20250910080954_0023_D.DNG",  # 318.1°
        "DJI_20250910080957_0024_D.DNG",  # 303.9°
        "DJI_20250910081000_0025_D.DNG",  # 310.5°
    ]
    
    image_dir = Path("/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002/Flight1")
    
    for filename in test_images:
        # Get metadata
        row = df[df['filename'] == filename]
        if row.empty:
            continue
            
        flight_heading = row.iloc[0]['flight_heading']
        
        # Load image
        image_path = image_dir / filename
        if not image_path.exists():
            logger.warning(f"Image not found: {image_path}")
            continue
        
        with rawpy.imread(str(image_path)) as raw:
            rgb_image = raw.postprocess(
                use_camera_wb=True,
                half_size=True,  # Smaller for testing
                no_auto_bright=True,
                output_bps=8,
                bright=1.0
            )
        
        # Apply corrected rotation
        corrected_angle = normalize_rotation_angle(flight_heading)
        rotated_image = rotate_image(rgb_image, corrected_angle)
        
        # Save result
        output_path = f"corrected_{filename[:-4]}_heading_{flight_heading:.1f}_rot_{corrected_angle:.1f}.jpg"
        cv2.imwrite(output_path, cv2.cvtColor(rotated_image, cv2.COLOR_RGB2BGR))
        
        logger.info(f"{filename}: heading {flight_heading:.1f}° -> rotation {corrected_angle:.1f}° -> {output_path}")

if __name__ == "__main__":
    main()
